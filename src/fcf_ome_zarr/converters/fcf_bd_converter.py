"""Converter for the BD S8 and A8 cell sorter imaging data at UZH FCF"""

import json
import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import flowio
import ngio
import numpy as np
import polars as pl
import tifffile
from ngio.tables import FeatureTable, RoiTable
from ngio.tables.v1._feature_table import FeatureTableMeta
from pydantic import Field, validate_call
from zarr import Array
from zarr.storage import LocalStore

from fcf_ome_zarr.constants import (
    EVENT_INDEX_KEY,
    FCS_EVENTS_TABLE,
    FCS_METADATA_FILE,
    FOV_HISTOGRAM_TABLE,
    FOV_ROI_TABLE,
    IMAGE_ROI_TABLE,
    NGFF_VERSION,
    PROCESSING_ROI_TABLE,
    TABLE_BACKEND,
    UINT16_MAX_INTENSITY,
)
from fcf_ome_zarr.converters.mosaic import (
    ImageShape,
    MosaicLayout,
    PixelSize,
    read_tiff_metadata,
)
from fcf_ome_zarr.converters.utils import (
    AdvancedBDConverterParameters,
    MosaicParameters,
    OutputDtype,
)
from fcf_ome_zarr.histogram import FovHistogram
from fcf_ome_zarr.readers.cvw import IMAGE_WIDTH, CvwFile
from fcf_ome_zarr.utils import sanitize_string


@validate_call
def fcf_bd_converter(
    *,
    # Fractal parameters
    zarr_dir: str,
    # Input parameters
    input_path: str,
    fcs_file_path: Optional[str] = None,
    zarr_name: Optional[str] = None,
    overwrite: bool = True,
    advanced_parameters: AdvancedBDConverterParameters = Field(  # noqa: B008
        default_factory=AdvancedBDConverterParameters
    ),
) -> dict | None:
    """Convert BD S8 or A8 images into a single mosaic OME-Zarr image.

    The images are read either from a folder of TIFF files, or reconstructed
    directly from the raw waveforms of a `.cvw` file.

    The images are placed in the mosaic following the chosen layout, and each is
    recorded as a ROI in the "FOV_ROI_table". The "processing_ROI_table" splits
    the mosaic into blocks of whole images, to run downstream tasks block by block.
    The "FOV_histogram_table" holds the per-channel histogram of the image pixels,
    without the padding between images.
    If an FCS file is given, its raw event data is saved as the "fcs_events"
    feature table.

    Args:
        zarr_dir: path of the directory where the new OME-Zarrs will be
            created.
            (standard argument for Fractal tasks, managed by Fractal server).
        input_path: Path to the BD S8 or A8 recording to convert. Either a
            folder containing the exported TIFF files, or a `.cvw` waveform
            file.
        fcs_file_path: Path to the FCS file of the same recording. If provided,
            all its events are saved as the "fcs_events" feature table,
            while its metadata is saved under in a "fcs_metadata.json" file
            next to the image "zarr.json". If None, the task will look for it
            in the same folder as input_path.
        zarr_name: Name of the output OME-Zarr, without the ".ome.zarr"
            extension. If None, the name of the TIFF folder or of the
            `.cvw` file is used, with special characters replaced by underscores.
        overwrite (bool): Whether to overwrite an existing OME-Zarr image.
            Defaults to True.
        advanced_parameters: Advanced processing and storage parameters.
    """
    fake_a_plate = advanced_parameters.output.fake_a_plate
    add_z_singleton = advanced_parameters.output.add_z_singleton
    dtype = advanced_parameters.output.dtype

    logging.info(f"Processing {input_path=}")
    fcs_path = _find_fcs_file(
        Path(input_path), fcs_file_path, advanced_parameters.strict_mode
    )
    source = _open_source(
        Path(input_path),
        advanced_parameters.convert_first_n_events,
        advanced_parameters.mosaic,
    )
    layout = source.layout

    if zarr_name is None:
        zarr_name = sanitize_string(source.name)
    # Either the fake plate or the image, depending on fake_a_plate
    mosaic_url = f"{zarr_name}.ome.zarr"
    # Image list attributes, only set for the fake plate
    attributes: dict[str, str] = {}
    if fake_a_plate:
        plate = ngio.create_empty_plate(
            f"{zarr_dir}/{mosaic_url}",
            name=zarr_name,
            ngff_version=NGFF_VERSION,
            overwrite=overwrite,
        )
        image_path = plate.add_image(row="A", column=1, image_path="0")
        zarr_url = Path(f"{zarr_dir}/{mosaic_url}/{image_path}")
        attributes = {"plate": mosaic_url, "well": "".join(image_path.split("/")[:2])}

    else:
        zarr_url = Path(f"{zarr_dir}/{mosaic_url}")

    logging.info(
        f"Mosaic of {layout.n_images} images: {layout.size.y} y x {layout.size.x} x"
    )

    # Chunks and shards hold a single channel
    z_dims = (1,) if add_z_singleton else ()
    chunks = (1, *z_dims, *layout.chunk)
    shards = (1, *z_dims, *layout.shard) if layout.shard else None
    logging.info(f"Chunks: {chunks}, shards: {shards}")

    # Create OME-Zarr
    # TODO: consider more robust alternative to local store
    store = LocalStore(zarr_url)
    ome_zarr_container = ngio.create_empty_ome_zarr(
        store,
        shape=(layout.n_channels, *z_dims, *layout.size),
        axes_names=["c", "z", "y", "x"] if add_z_singleton else ["c", "y", "x"],
        pixelsize=layout.pixel_size,
        channels_meta=list(layout.channel_labels),
        dtype=dtype,
        chunks=chunks,
        shards=shards,
        overwrite=overwrite,
        ngff_version=NGFF_VERSION,
    )
    ngio_image = ome_zarr_container.get_image()

    # Write whole chunks (or shards) at once, so each is written only once
    histogram = FovHistogram(layout.channel_labels, dtype)
    _write_mosaic(
        zarr_array=ngio_image.zarr_array,
        source=source,
        block_size=layout.shard or layout.chunk,
        add_z_singleton=add_z_singleton,
        dtype=dtype,
        histogram=histogram,
    )

    # --- Create ROI table ---
    rois = [layout.get_roi(i) for i in range(layout.n_images)]
    roi_table = RoiTable(rois=rois)
    ome_zarr_container.add_table(
        FOV_ROI_TABLE, roi_table, overwrite=overwrite, backend=TABLE_BACKEND
    )
    ome_zarr_container.add_table(
        PROCESSING_ROI_TABLE,
        RoiTable(rois=layout.get_processing_rois()),
        overwrite=overwrite,
        backend=TABLE_BACKEND,
    )

    ome_zarr_container.add_table(
        FOV_HISTOGRAM_TABLE,
        histogram.to_table(),
        overwrite=overwrite,
        backend=TABLE_BACKEND,
    )

    # Genereate a ROI table that covers the full image
    image_roi_table = ngio_image.build_image_roi_table()
    ome_zarr_container.add_table(
        IMAGE_ROI_TABLE, image_roi_table, overwrite=overwrite, backend=TABLE_BACKEND
    )

    if fcs_path is not None:
        ome_zarr_container.add_table(
            FCS_EVENTS_TABLE,
            read_fcs_events(fcs_path),
            overwrite=overwrite,
            backend=TABLE_BACKEND,
        )
        write_fcs_metadata(fcs_path, zarr_url / FCS_METADATA_FILE)

    ngio_image.consolidate(mode="auto")
    # Set contrast limits for viewers, from the FOV pixels only
    ome_zarr_container.set_channel_windows(starts_ends=histogram.viewer_windows())

    return {
        "image_list_updates": [{"zarr_url": str(zarr_url), "attributes": attributes}]
    }


def _find_fcs_file(
    input_path: Path, fcs_file_path: Optional[str], strict_mode: bool
) -> Optional[Path]:
    """Return the FCS file of the recording, or None if there is none.

    If no path is given, a `.cvw` input uses the FCS file with the same name next
    to it. Without an FCS file, raises in strict mode and warns otherwise.
    """
    if fcs_file_path is not None:
        fcs_path = Path(fcs_file_path)
        if not fcs_path.is_file():
            raise FileNotFoundError(f"FCS file {fcs_path} not found")
        return fcs_path

    if input_path.suffix == ".cvw":
        fcs_path = input_path.with_suffix(".fcs")
        if fcs_path.is_file():
            logging.info(f"Using FCS file {fcs_path} found next to the .cvw file")
            return fcs_path

    message = f"No FCS file given or found for {input_path}"
    if strict_mode:
        raise FileNotFoundError(message)
    logging.warning(f"{message}, the FCS events are not saved")
    return None


def float_to_uint16(img: np.ndarray) -> np.ndarray:
    """Clip to [0, UINT16_MAX_INTENSITY] and scale linearly to [0, 65535]."""
    max_uint16 = np.iinfo(np.uint16).max
    scaled = np.clip(img, 0, UINT16_MAX_INTENSITY) * (max_uint16 / UINT16_MAX_INTENSITY)
    return np.round(scaled).astype(np.uint16)


@dataclass(frozen=True)
class MosaicSource:
    """Images to place in the mosaic.

    Attributes:
        name: Default name of the output OME-Zarr, before sanitizing.
        layout: Mosaic layout, with the position of each image.
        read_image: Returns the (c, y, x) float32 image `i`.
    """

    name: str
    layout: MosaicLayout
    read_image: Callable[[int], np.ndarray]


def _open_source(
    input_path: Path,
    convert_first_n_events: Optional[int],
    mosaic: MosaicParameters,
) -> MosaicSource:
    """Pick the TIFF folder or the `.cvw` route, depending on the input path.

    If `convert_first_n_events` is given, only the first N events are used.
    """
    if input_path.is_dir():
        return _open_tiff_folder(input_path, convert_first_n_events, mosaic)
    if input_path.suffix == ".cvw" and input_path.is_file():
        return _open_cvw_file(input_path, convert_first_n_events, mosaic)
    raise ValueError(
        f"Input path {input_path} is neither a folder of TIFF files nor a .cvw file"
    )


def _open_tiff_folder(
    tiff_folder: Path, convert_first_n_events: Optional[int], mosaic: MosaicParameters
) -> MosaicSource:
    """Images from a folder of TIFF files, one image per file in sorted order.

    TIFF images are in subdirs containing up to 10000 images each, but their ID is
    unique across the whole folder.
    """
    tif_paths = sorted(tiff_folder.rglob("*.tif*"))[:convert_first_n_events]

    def read_image(i: int) -> np.ndarray:
        with tifffile.TiffFile(tif_paths[i]) as tif:
            # Load all pages explicitly
            img = tif.asarray(key=slice(None)).astype(np.float32)
        if img.ndim == 2:
            raise ValueError(f"TIFF image {tif_paths[i]} only contains one channel")
        return img

    metadata = read_tiff_metadata(tif_paths)
    layout = MosaicLayout(
        shapes=metadata.shapes,
        pixel_size=metadata.pixel_size,
        channel_labels=metadata.channel_labels,
        parameters=mosaic,
    )
    return MosaicSource(name=tiff_folder.name, layout=layout, read_image=read_image)


def _open_cvw_file(
    cvw_path: Path, convert_first_n_events: Optional[int], mosaic: MosaicParameters
) -> MosaicSource:
    """Images reconstructed from a `.cvw` file, one image per event."""
    cvw = CvwFile(cvw_path)
    # Image sizes come from the file index, without reconstructing any image
    n_rows = cvw.n_rows[:convert_first_n_events]
    pixel_size_y, pixel_size_x = cvw.pixel_size
    layout = MosaicLayout(
        shapes=[ImageShape(y=int(n), x=IMAGE_WIDTH) for n in n_rows],
        pixel_size=PixelSize(y=pixel_size_y, x=pixel_size_x),
        channel_labels=tuple(sanitize_string(name) for name in cvw.channel_names),
        parameters=mosaic,
    )
    return MosaicSource(name=cvw_path.stem, layout=layout, read_image=cvw.read_image)


def _write_mosaic(
    zarr_array: Array,
    source: MosaicSource,
    block_size: tuple[int, int],
    add_z_singleton: bool,
    dtype: OutputDtype,
    histogram: FovHistogram,
) -> None:
    """Fill the mosaic block by block, with the images placed as in the layout.

    Each block holds only whole images. It is assembled in memory for all
    channels, zero-padded, and written with a single assignment, so each chunk
    (or shard) is written only once. Blocks without images are not written, and
    read as zeros. Each image is counted in the histogram as it is placed, so the
    padding is not counted.

    Args:
        zarr_array: Mosaic array, (c, y, x) or (c, z, y, x) with a singleton z.
        source: Images to place in the mosaic, with their layout.
        block_size: (y, x) block size in pixels, a whole number of chunks.
        add_z_singleton: Whether the array has a singleton z axis.
        dtype: Data type of the mosaic. For uint16, each image is converted with
            `float_to_uint16`.
        histogram: Histogram of the output dtype, updated with each image.
    """
    layout = source.layout
    block_y, block_x = block_size
    images_by_block: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (y0, x0) in enumerate(layout.origins):
        images_by_block[y0 // block_y, x0 // block_x].append(i)

    for (row, col), images in images_by_block.items():
        ys = slice(row * block_y, min((row + 1) * block_y, layout.size.y))
        xs = slice(col * block_x, min((col + 1) * block_x, layout.size.x))
        block = np.zeros(
            (layout.n_channels, ys.stop - ys.start, xs.stop - xs.start),
            dtype=dtype,
        )
        for i in images:
            img = source.read_image(i)
            if img.shape[1:] != layout.shapes[i]:
                raise ValueError(
                    f"Image {i} has shape {img.shape[1:]}, expected {layout.shapes[i]}"
                )
            if dtype == "uint16":
                img = float_to_uint16(img)
            for label, channel in zip(layout.channel_labels, img, strict=True):
                histogram.add(label, channel)
            y0, x0 = layout.origins[i][0] - ys.start, layout.origins[i][1] - xs.start
            block[:, y0 : y0 + img.shape[1], x0 : x0 + img.shape[2]] = img

        if add_z_singleton:
            zarr_array[:, 0, ys, xs] = block
        else:
            zarr_array[:, ys, xs] = block


def read_fcs_events(fcs_path: Path) -> FeatureTable:
    """Read all events of an FCS file into a feature table indexed by event_index.

    Columns are the raw ($PnN) parameter names, unchanged. Values are read as
    float32, even for parameters stored as integers. The event_index is the
    position of the event in the file, which matches the FOV ROI names.
    """
    fcs = flowio.FlowData(fcs_path)
    events = fcs.as_array(preprocess=False).astype(np.float32)
    data = pl.DataFrame(events, schema=fcs.pnn_labels, orient="row")
    data = data.with_columns(pl.Series(EVENT_INDEX_KEY, np.arange(len(data))))
    return FeatureTable(data, meta=FeatureTableMeta(index_key=EVENT_INDEX_KEY))


def write_fcs_metadata(fcs_path: Path, metadata_path: Path) -> None:
    """Dump all TEXT keywords of an FCS file to a JSON file under "fcs_text".

    Keywords are as read by flowio (lowercased, without the leading "$"),
    values are the unchanged strings. An existing file is overwritten.
    """
    fcs = flowio.FlowData(fcs_path, only_text=True)
    with open(metadata_path, "w") as f:
        json.dump({"fcs_text": fcs.text}, f, indent=2)


if __name__ == "__main__":
    from fractal_task_tools.task_wrapper import run_fractal_task

    run_fractal_task(task_function=fcf_bd_converter)
