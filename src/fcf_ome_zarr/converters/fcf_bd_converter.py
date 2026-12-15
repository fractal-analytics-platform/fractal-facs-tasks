"""Converter for the BD S8 and A8 cell sorter imaging data at UZH FCF"""

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import ngio
import numpy as np
import tifffile
from ngio import Roi
from ngio.tables import RoiTable
from pydantic import Field, validate_call
from zarr import Array
from zarr.storage import LocalStore

from fcf_ome_zarr.constants import (
    FCS_EVENTS_TABLE,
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
    BDInput,
    CvwInput,
    OutputDtype,
    OutputParameters,
    TiffInput,
)
from fcf_ome_zarr.fcs import BdRecordingMeta, FcsEventsTable
from fcf_ome_zarr.fcs.bd import bd_waveform_present
from fcf_ome_zarr.histogram import FovHistogram
from fcf_ome_zarr.readers.cvw import IMAGE_WIDTH, CvwFile
from fcf_ome_zarr.utils import sanitize_string

# Event index of a vendor TIFF, from its name, e.g. "Demo recording_00000012.tiff"
TIFF_EVENT_PATTERN = re.compile(r"_(\d{8})\.tiff?$")


@validate_call
def fcf_bd_converter(
    *,
    # Fractal parameters
    zarr_dir: str,
    # Input parameters
    input_parameters: BDInput,
    overwrite: bool = True,
    advanced_parameters: AdvancedBDConverterParameters = Field(  # noqa: B008
        default_factory=AdvancedBDConverterParameters
    ),
) -> dict:
    """Convert BD S8 or A8 images into mosaic OME-Zarr images.

    The images are read either from a folder of TIFF files, or reconstructed
    directly from the raw waveforms of `.cvw` files. A folder of `.cvw` files is
    converted to one OME-Zarr per file.

    The images are placed in the mosaic following the chosen layout, and each is
    recorded as a ROI in the "FOV_ROI_table". The "processing_ROI_table" splits
    the mosaic into blocks of whole images, to run downstream tasks block by block.
    Events recorded without an image are skipped, with a warning.
    The "FOV_histogram_table" holds the per-channel histogram of the image pixels,
    without the padding between images.
    If an FCS file is given or found, its raw event data is saved as the
    "fcs_events" feature table, with the main recording metadata and all its
    keywords in the table metadata.

    Args:
        zarr_dir: path of the directory where the new OME-Zarrs will be
            created.
            (standard argument for Fractal tasks, managed by Fractal server).
        input_parameters: BD recording to convert, as `.cvw` or TIFF files.
        overwrite (bool): Whether to overwrite an existing OME-Zarr image.
            Defaults to True.
        advanced_parameters: Advanced processing and storage parameters.
    """
    # Open all recordings first, to fail before converting anything
    sources = MosaicSource.from_parameters(input_parameters, advanced_parameters)
    image_list_updates = [
        _convert_recording(
            zarr_dir=zarr_dir,
            source=source,
            overwrite=overwrite,
            output=advanced_parameters.output,
        )
        for source in sources
    ]
    return {"image_list_updates": image_list_updates}


def _convert_recording(
    *,
    zarr_dir: str,
    source: "MosaicSource",
    overwrite: bool,
    output: OutputParameters,
) -> dict:
    """Write one recording as a mosaic OME-Zarr and return its image list update."""
    fake_a_plate = output.fake_a_plate
    add_z_singleton = output.add_z_singleton
    dtype = output.dtype

    layout = source.layout
    zarr_name = source.zarr_name
    logging.info(f"Converting {zarr_name}")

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
    # One ROI per image, named after its event index
    rois = [
        Roi(name=str(event), slices=layout.get_roi(i).slices, space="world")
        for i, event in enumerate(source.event_indices)
    ]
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

    if source.fcs_events is not None:
        ome_zarr_container.add_table(
            FCS_EVENTS_TABLE,
            source.fcs_events,
            overwrite=overwrite,
            backend=TABLE_BACKEND,
        )

    ngio_image.consolidate(mode="auto")
    # Set contrast limits for viewers, from the FOV pixels only
    ome_zarr_container.set_channel_windows(starts_ends=histogram.viewer_windows())

    return {"zarr_url": str(zarr_url), "attributes": attributes}


def float_to_uint16(img: np.ndarray) -> np.ndarray:
    """Clip to [0, UINT16_MAX_INTENSITY] and scale linearly to [0, 65535]."""
    max_uint16 = np.iinfo(np.uint16).max
    scaled = np.clip(img, 0, UINT16_MAX_INTENSITY) * (max_uint16 / UINT16_MAX_INTENSITY)
    return np.round(scaled).astype(np.uint16)


@dataclass(frozen=True)
class _TiffFiles:
    """TIFF files of a recording, one multi-channel image per file."""

    paths: dict[int, Path]

    def read_image(self, event: int) -> np.ndarray:
        """Return the (c, y, x) float32 image of event `event`."""
        with tifffile.TiffFile(self.paths[event]) as tif:
            # Load all pages explicitly
            img = tif.asarray(key=slice(None)).astype(np.float32)
        if img.ndim == 2:
            raise ValueError(
                f"TIFF image {self.paths[event]} only contains one channel"
            )
        return img


@dataclass(frozen=True)
class MosaicSource:
    """One recording to convert: its images, FCS events and output name.

    Attributes:
        zarr_name: Name of the output OME-Zarr, without the ".ome.zarr" extension.
        layout: Mosaic layout, with the position of each image.
        event_indices: Event index of each image of the layout, i.e. the position
            of its event in the FCS file.
        reader: Reads the (c, y, x) float32 image of an event with
            `read_image(event)`.
        fcs_events: Events of the FCS file, or None to save no events.
    """

    zarr_name: str
    layout: MosaicLayout
    event_indices: list[int]
    reader: CvwFile | _TiffFiles
    fcs_events: Optional[FcsEventsTable]

    @classmethod
    def from_parameters(
        cls,
        input_parameters: BDInput,
        advanced_parameters: AdvancedBDConverterParameters,
    ) -> list["MosaicSource"]:
        """Open each recording of the input, depending on its type."""
        match input_parameters.input_type:
            case "tiff":
                return [cls._from_tiff_folder(input_parameters, advanced_parameters)]
            case "cvw":
                return cls._from_cvw_files(input_parameters, advanced_parameters)

    @classmethod
    def _from_tiff_folder(
        cls, tiff_input: TiffInput, advanced_parameters: AdvancedBDConverterParameters
    ) -> "MosaicSource":
        """Images from a folder of TIFF files, one image per file.

        TIFF images are in subdirs containing up to 10000 images each. Each file
        name ends with the event index, unique across the whole folder. Images are
        in event order. Raises if there are TIFF files at any other depth, e.g.
        for a folder holding several image folders.
        The FCS file is used only if its path is given.
        """
        tiff_folder = Path(tiff_input.input_path)
        tif_paths = sorted(tiff_folder.glob("*/*.tif*"))
        if len(tif_paths) != len(list(tiff_folder.rglob("*.tif*"))):
            raise ValueError(
                f"{tiff_folder} has TIFF files outside its direct subfolders. Expected "
                "a single image folder, with the TIFF files in its numbered subfolders"
            )
        if not tif_paths:
            raise FileNotFoundError(
                f"No TIFF files found in the subfolders of {tiff_folder}"
            )
        paths_by_event = {cls._tiff_event_index(path): path for path in tif_paths}

        fcs_events = None
        if tiff_input.fcs_file_path is not None:
            fcs_path = Path(tiff_input.fcs_file_path)
            if not fcs_path.is_file():
                raise FileNotFoundError(f"FCS file {fcs_path} not found")
            fcs_events = FcsEventsTable.from_fcs(
                fcs_path, BdRecordingMeta.from_fcs_text
            )
        else:
            cls._no_fcs_file(
                f"No FCS file given for {tiff_folder}", advanced_parameters.strict_mode
            )

        has_image = np.zeros(max(paths_by_event) + 1, dtype=bool)
        has_image[list(paths_by_event)] = True
        event_indices = cls._event_indices(
            has_image,
            fcs_events,
            advanced_parameters.convert_first_n_events,
            tiff_folder,
        )

        metadata = read_tiff_metadata([paths_by_event[e] for e in event_indices])
        layout = MosaicLayout(
            shapes=metadata.shapes,
            pixel_size=metadata.pixel_size,
            channel_labels=metadata.channel_labels,
            parameters=advanced_parameters.mosaic,
        )
        return cls(
            zarr_name=tiff_input.zarr_name or sanitize_string(tiff_folder.name),
            layout=layout,
            event_indices=event_indices,
            reader=_TiffFiles(paths_by_event),
            fcs_events=fcs_events,
        )

    @classmethod
    def _from_cvw_files(
        cls, cvw_input: CvwInput, advanced_parameters: AdvancedBDConverterParameters
    ) -> list["MosaicSource"]:
        """Images reconstructed from one or more `.cvw` files, one per waveform.

        Events without a waveform have no image. The input is a `.cvw` file, or a
        folder: each `.cvw` file directly inside it is its own recording. Each
        recording is named after its `.cvw` file, and uses the FCS file with the same
        name next to it. Recordings without images are skipped. Raises if there is no
        `.cvw` file, if two files would give the same OME-Zarr name, if the FCS file
        does not have the same events, or if no recording has images.
        """
        input_path = Path(cvw_input.input_path)
        if input_path.is_dir():
            cvw_paths = sorted(input_path.glob("*.cvw"))
            if not cvw_paths:
                raise FileNotFoundError(f"No .cvw files found in {input_path}")
        elif input_path.suffix == ".cvw" and input_path.is_file():
            cvw_paths = [input_path]
        else:
            raise ValueError(
                f"Input path {input_path} is neither a .cvw file nor a folder"
            )

        zarr_names = [sanitize_string(path.stem) for path in cvw_paths]
        duplicates = sorted({name for name in zarr_names if zarr_names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"Several .cvw files in {input_path} give the same OME-Zarr names: "
                f"{duplicates}"
            )

        sources = []
        for cvw_path, zarr_name in zip(cvw_paths, zarr_names, strict=True):
            cvw = CvwFile(cvw_path)
            if not cvw.has_waveform.any():
                logging.warning(f"{cvw_path} has no images, it is skipped")
                continue
            fcs_path = cls._fcs_file_next_to(cvw_path, advanced_parameters.strict_mode)
            fcs_events = None
            if fcs_path is not None:
                fcs_events = FcsEventsTable.from_fcs(
                    fcs_path, BdRecordingMeta.from_fcs_text
                )
            event_indices = cls._event_indices(
                cvw.has_waveform,
                fcs_events,
                advanced_parameters.convert_first_n_events,
                cvw_path,
            )

            # Image sizes come from the file index, without reconstructing any image
            pixel_size_y, pixel_size_x = cvw.pixel_size
            layout = MosaicLayout(
                shapes=[
                    ImageShape(y=int(cvw.n_rows[e]), x=IMAGE_WIDTH)
                    for e in event_indices
                ],
                pixel_size=PixelSize(y=pixel_size_y, x=pixel_size_x),
                channel_labels=tuple(sanitize_string(n) for n in cvw.channel_names),
                parameters=advanced_parameters.mosaic,
            )
            sources.append(
                cls(
                    zarr_name=zarr_name,
                    layout=layout,
                    event_indices=event_indices,
                    reader=cvw,
                    fcs_events=fcs_events,
                )
            )
        if not sources:
            raise ValueError(f"No images to convert in {input_path}")
        return sources

    @classmethod
    def _fcs_file_next_to(cls, cvw_path: Path, strict_mode: bool) -> Optional[Path]:
        """Return the FCS file with the same name next to the `.cvw` file, if any."""
        fcs_path = cvw_path.with_suffix(".fcs")
        if fcs_path.is_file():
            logging.info(f"Using FCS file {fcs_path} found next to the .cvw file")
            return fcs_path
        cls._no_fcs_file(f"No FCS file found next to {cvw_path}", strict_mode)
        return None

    @staticmethod
    def _tiff_event_index(path: Path) -> int:
        """Event index of a TIFF file, from the end of its name."""
        match = TIFF_EVENT_PATTERN.search(path.name)
        if match is None:
            raise ValueError(
                f"TIFF file {path} does not end with an 8-digit event index, "
                "e.g. '_00000012.tiff'"
            )
        return int(match.group(1))

    @staticmethod
    def _event_indices(
        has_image: np.ndarray,
        fcs_events: Optional[FcsEventsTable],
        n_first: Optional[int],
        source: Path,
    ) -> list[int]:
        """Indices of the first `n_first` events with an image, warning about skipped.

        With FCS events, raises unless each event has an image exactly if its
        WaveformPresent is 1.

        Args:
            has_image: Whether each event, from event 0, has an image.
            fcs_events: Events of the FCS file of the recording, if any.
            n_first: Number of events with an image to convert, or None for all.
            source: Image file or folder, for the messages.
        """
        if fcs_events is not None:
            waveform = bd_waveform_present(fcs_events.lazy_frame)
            if len(has_image) > len(waveform):
                raise ValueError(
                    f"{source} has images up to event {len(has_image) - 1}, but its "
                    f"FCS file has only {len(waveform)} events"
                )
            # The events after the last image have none
            has_image = np.pad(has_image, (0, len(waveform) - len(has_image)))
            mismatch = np.flatnonzero(has_image != waveform)
            if mismatch.size:
                raise ValueError(
                    f"Events {mismatch.tolist()} of {source} do not match its FCS "
                    "file: an event has an image exactly if its WaveformPresent is 1"
                )

        events = np.flatnonzero(has_image)[:n_first]
        # Events without an image, up to the last converted one
        skipped = np.flatnonzero(~has_image[: events[-1] + 1 if events.size else None])
        if skipped.size:
            logging.warning(
                f"{source}: events {skipped.tolist()} have no image and are skipped"
            )
        return events.tolist()

    @staticmethod
    def _no_fcs_file(message: str, strict_mode: bool) -> None:
        """Raise in strict mode, warn otherwise."""
        if strict_mode:
            raise FileNotFoundError(message)
        logging.warning(f"{message}, the FCS events are not saved")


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
            event = source.event_indices[i]
            img = source.reader.read_image(event)
            if img.shape[1:] != layout.shapes[i]:
                raise ValueError(
                    f"Image of event {event} has shape {img.shape[1:]}, expected "
                    f"{layout.shapes[i]}"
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


if __name__ == "__main__":
    from fractal_task_tools.task_wrapper import run_fractal_task

    run_fractal_task(task_function=fcf_bd_converter)
