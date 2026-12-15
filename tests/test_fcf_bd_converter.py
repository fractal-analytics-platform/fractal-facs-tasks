import shutil
from collections.abc import Callable
from pathlib import Path

import flowio
import numpy as np
import pytest
import tifffile
import zarr
from ngio import OmeZarrContainer, open_ome_zarr_container, open_ome_zarr_plate

from fcf_ome_zarr.constants import (
    FLOAT_HISTOGRAM_N_BINS,
    UINT16_MAX_INTENSITY,
    WINDOW_PERCENTILES,
)
from fcf_ome_zarr.converters.fcf_bd_converter import (
    MosaicSource,
    _TiffFiles,
    _write_mosaic,
    fcf_bd_converter,
)
from fcf_ome_zarr.converters.mosaic import ImageShape, MosaicLayout, PixelSize
from fcf_ome_zarr.converters.utils import (
    AdvancedBDConverterParameters,
    CvwInput,
    MosaicLayoutType,
    MosaicParameters,
    OutputDtype,
    OutputParameters,
    TiffInput,
)
from fcf_ome_zarr.fcs import FcsEventsTable
from fcf_ome_zarr.histogram import FovHistogram
from fcf_ome_zarr.utils import sanitize_string
from tests.example_data import (
    BD_CHANNEL_LABELS,
    EXAMPLE_BD_DATASETS,
    EXAMPLE_MOSAIC,
    ExampleBDDataset,
)


@pytest.fixture(params=list(EXAMPLE_BD_DATASETS))
def example_bd_dataset(request: pytest.FixtureRequest) -> ExampleBDDataset:
    """Each example dataset (BD S8 and BD A8) in turn."""
    return EXAMPLE_BD_DATASETS[request.param]


@pytest.mark.parametrize("add_z_singleton", [True, False])
def test_converter_writes_mosaic_image(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset, add_z_singleton: bool
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(example_bd_dataset.tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=EXAMPLE_MOSAIC,
            output=OutputParameters(add_z_singleton=add_z_singleton),
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    image = open_ome_zarr_container(zarr_url).get_image()

    # 4 tiles in a 2 x 2 grid
    if add_z_singleton:
        assert image.axes == ("c", "z", "y", "x")
        assert image.shape == (6, 1, *example_bd_dataset.mosaic_size)
    else:
        assert image.axes == ("c", "y", "x")
        assert image.shape == (6, *example_bd_dataset.mosaic_size)
    assert image.dtype == "uint16"
    assert image.pixel_size.y == pytest.approx(60 / 104 / 1.2)
    assert image.pixel_size.x == pytest.approx(60 / 104)


@pytest.fixture
def large_tiff_dir(tmp_path: Path, make_tiff: Callable[..., Path]) -> Path:
    """100 synthetic 200 x 300 px TIFFs with 2 channels.

    They form a 12 x 9 tile mosaic of 2400 x 2700 px, large enough that the
    chunks and shards in the tests are not clipped to the mosaic size.
    """
    tiff_dir = tmp_path / "large_tiffs"
    for i in range(100):
        make_tiff(f"large_tiffs/00000000/img_{i:08d}.tif", shape=(2, 200, 300))
    return tiff_dir


# The all-zero TIFFs give (0, 0) windows; windows are tested on the example data
@pytest.mark.filterwarnings("ignore:.*is not strictly increasing")
@pytest.mark.parametrize("layout", ["row", "column"])
def test_without_sharding_chunks_hold_whole_images(
    tmp_path: Path, large_tiff_dir: Path, layout: MosaicLayoutType
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(large_tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=MosaicParameters(layout=layout, target_chunk_size=1000),
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    array = open_ome_zarr_container(zarr_url).get_image().zarr_array

    # Images are 200 x 300 px. Row: 5 x 3.3 tiles, rounded to 5 x 3 tiles.
    # Column: 1000 px high, with 3 columns of 300 px.
    # Each chunk holds a single channel.
    assert array.chunks == (1, 1000, 900)
    assert array.shards is None


# The all-zero TIFFs give (0, 0) windows; windows are tested on the example data
@pytest.mark.filterwarnings("ignore:.*is not strictly increasing")
@pytest.mark.parametrize("layout", ["row", "column"])
def test_with_sharding_shards_are_n_by_n_chunks(
    tmp_path: Path, large_tiff_dir: Path, layout: MosaicLayoutType
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(large_tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=MosaicParameters(
                layout=layout, target_chunk_size=1000, chunks_per_shard=2
            ),
            output=OutputParameters(add_z_singleton=True),
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    array = open_ome_zarr_container(zarr_url).get_image().zarr_array

    # 2 x 2 chunks of 1000 x 900 px, each shard holds a single channel
    assert array.chunks == (1, 1, 1000, 900)
    assert array.shards == (1, 1, 2000, 1800)


@pytest.mark.parametrize(
    "mosaic",
    [
        MosaicParameters(layout="row"),
        # Small enough to spread the 4 example images over several columns
        MosaicParameters(layout="column", target_chunk_size=150),
    ],
    ids=["row", "column"],
)
@pytest.mark.parametrize("add_z_singleton", [True, False])
def test_fov_rois_match_source_tiff_pages(
    tmp_path: Path,
    example_bd_dataset: ExampleBDDataset,
    add_z_singleton: bool,
    mosaic: MosaicParameters,
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(example_bd_dataset.tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=mosaic,
            output=OutputParameters(add_z_singleton=add_z_singleton, dtype="float32"),
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    ome_zarr = open_ome_zarr_container(zarr_url)
    image = ome_zarr.get_image()
    rois = ome_zarr.get_roi_table("FOV_ROI_table").rois()

    tif_paths = sorted(example_bd_dataset.tiff_dir.rglob("*.tif*"))
    assert [roi.name for roi in rois] == [str(i) for i in range(len(tif_paths))]

    n_nonzero = 0
    for roi, tif_path in zip(rois, tif_paths, strict=True):
        roi_data = image.get_roi_as_numpy(roi)
        if add_z_singleton:
            roi_data = roi_data[:, 0]
        # Read each page on its own, independently of how tifffile groups
        # them into series (one 3D series for the standalone image extractor,
        # one 2D series per page for the FlowJo plugin)
        with tifffile.TiffFile(tif_path) as tif:
            pages = [page.asarray() for page in tif.pages]
        assert len(pages) == roi_data.shape[0]
        for channel_data, page in zip(roi_data, pages, strict=True):
            assert page.dtype == channel_data.dtype == np.float32
            # Compare the raw bits, so NaNs and signed zeros must match too
            assert np.array_equal(channel_data.view(np.uint32), page.view(np.uint32))
            n_nonzero += np.count_nonzero(page)

    # Everything outside the ROIs is zero padding
    assert np.count_nonzero(image.get_as_numpy()) == n_nonzero


def test_uint16_output_scales_0_to_8_to_full_range(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(example_bd_dataset.tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            output=OutputParameters(dtype="uint16")
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    ome_zarr = open_ome_zarr_container(zarr_url)
    image = ome_zarr.get_image()
    assert image.dtype == "uint16"

    # First tile: negative values are clipped to 0, 8 maps to 65535
    roi = ome_zarr.get_roi_table("FOV_ROI_table").rois()[0]
    tif_path = sorted(example_bd_dataset.tiff_dir.rglob("*.tif*"))[0]
    with tifffile.TiffFile(tif_path) as tif:
        pages = np.stack([page.asarray() for page in tif.pages])
    expected = np.round(np.clip(pages, 0, 8) * 65535 / 8).astype(np.uint16)
    np.testing.assert_array_equal(image.get_roi_as_numpy(roi), expected)


def test_converter_writes_image_inside_fake_plate(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    tiff_dir = example_bd_dataset.tiff_dir
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=EXAMPLE_MOSAIC,
            output=OutputParameters(fake_a_plate=True),
        ),
    )
    # The plate is named after the TIFF folder by default
    # The test also checks if the folder name was properly sanitized
    plate_url = f"{sanitize_string(tiff_dir.name)}.ome.zarr"
    (image_update,) = result["image_list_updates"]
    assert image_update["zarr_url"] == str(tmp_path / plate_url / "A/01/0")
    assert image_update["attributes"] == {"plate": plate_url, "well": "A01"}

    plate = open_ome_zarr_plate(tmp_path / plate_url)
    assert plate.wells_paths() == ["A/01"]
    assert plate.images_paths() == ["A/01/0"]

    image = open_ome_zarr_container(image_update["zarr_url"]).get_image()
    assert image.shape == (6, *example_bd_dataset.mosaic_size)


@pytest.mark.parametrize("zarr_name", [None, "my_mosaic"])
def test_zarr_name_sets_output_name(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset, zarr_name: str | None
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(
            input_path=str(example_bd_dataset.tiff_dir),
            zarr_name=zarr_name,
        ),
        zarr_dir=str(tmp_path),
    )

    expected_name = zarr_name or sanitize_string(example_bd_dataset.tiff_dir.name)
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    assert zarr_url == str(tmp_path / f"{expected_name}.ome.zarr")


def test_converter_writes_roi_tables(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(example_bd_dataset.tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(mosaic=EXAMPLE_MOSAIC),
    )
    ome_zarr = open_ome_zarr_container(result["image_list_updates"][0]["zarr_url"])

    assert set(ome_zarr.list_tables()) == {
        "FOV_ROI_table",
        "FOV_histogram_table",
        "image_ROI_table",
        "processing_ROI_table",
    }
    assert len(ome_zarr.get_roi_table("FOV_ROI_table").rois()) == 4
    assert len(ome_zarr.get_roi_table("image_ROI_table").rois()) == 1
    # EXAMPLE_MOSAIC has one image per chunk
    assert len(ome_zarr.get_roi_table("processing_ROI_table").rois()) == 4


def convert_with_padding(
    tmp_path: Path, tiff_dir: Path, dtype: OutputDtype
) -> tuple[OmeZarrContainer, np.ndarray]:
    """Convert with padding between the FOVs, and return the (c, n) FOV pixels."""
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            # Chunks taller than two images, so there is padding below each column
            mosaic=MosaicParameters(layout="column", target_chunk_size=150),
            output=OutputParameters(dtype=dtype),
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    ome_zarr = open_ome_zarr_container(zarr_url)
    image = ome_zarr.get_image()
    rois = ome_zarr.get_roi_table("FOV_ROI_table").rois()
    n_channels = len(image.channel_labels)
    fov_pixels = np.concatenate(
        [image.get_roi_as_numpy(roi).reshape(n_channels, -1) for roi in rois], axis=1
    )
    assert fov_pixels.shape[1] < image.shape[-2] * image.shape[-1]
    return ome_zarr, fov_pixels


@pytest.mark.parametrize("dtype", ["uint16", "float32"])
def test_histogram_counts_fov_pixels_only(
    tmp_path: Path,
    example_bd_dataset: ExampleBDDataset,
    dtype: OutputDtype,
):
    ome_zarr, fov_pixels = convert_with_padding(
        tmp_path, example_bd_dataset.tiff_dir, dtype
    )
    channel_labels = ome_zarr.get_image().channel_labels
    histogram = ome_zarr.get_table("FOV_histogram_table").dataframe
    assert list(histogram.columns) == ["bin_start", *channel_labels]

    for c, label in enumerate(channel_labels):
        counts = histogram[label].to_numpy()
        if dtype == "uint16":
            expected = np.bincount(fov_pixels[c], minlength=len(counts))
        else:
            expected, _ = np.histogram(
                fov_pixels[c],
                bins=len(counts),
                range=(-UINT16_MAX_INTENSITY, UINT16_MAX_INTENSITY),
            )
        np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize("dtype", ["uint16", "float32"])
def test_windows_are_percentiles_of_fov_pixels(
    tmp_path: Path,
    example_bd_dataset: ExampleBDDataset,
    dtype: OutputDtype,
):
    ome_zarr, fov_pixels = convert_with_padding(
        tmp_path, example_bd_dataset.tiff_dir, dtype
    )
    # Exact for uint16, within one bin below for float32
    bin_width = (
        0 if dtype == "uint16" else 2 * UINT16_MAX_INTENSITY / FLOAT_HISTOGRAM_N_BINS
    )

    channels = ome_zarr.get_image().channels_meta.channels
    for channel, pixels in zip(channels, fov_pixels, strict=True):
        window = channel.channel_visualisation
        start, end = np.percentile(pixels, WINDOW_PERCENTILES, method="inverted_cdf")
        assert start - bin_width <= window.start <= start
        assert end - bin_width <= window.end <= end


def test_converter_writes_channel_metadata(
    tmp_path: Path,
    example_bd_dataset: ExampleBDDataset,
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(example_bd_dataset.tiff_dir)),
        zarr_dir=str(tmp_path),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    image = open_ome_zarr_container(zarr_url).get_image()

    assert tuple(image.channel_labels) == BD_CHANNEL_LABELS
    data = image.get_as_numpy()
    for c, channel in enumerate(image.channels_meta.channels):
        window = channel.channel_visualisation
        # Windows are computed from the data, so they lie within its value range
        assert data[c].min() <= window.start < window.end <= data[c].max()


def test_convert_first_n_events_skips_remaining_tiffs(
    tmp_path: Path, mixed_tiff_dir: Path
):
    # The mismatching TIFF sorts last, converting it would raise
    # Update this if the example dataset changes
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(mixed_tiff_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=EXAMPLE_MOSAIC, convert_first_n_events=4
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    image = open_ome_zarr_container(zarr_url).get_image()

    # 4 tiles of (73, 104) pixels in a 2 x 2 grid
    assert image.shape == (6, 146, 208)


def test_mixed_folder_raises(tmp_path: Path, mixed_tiff_dir: Path):
    with pytest.raises(ValueError, match="mismatching channels"):
        fcf_bd_converter(
            input_parameters=TiffInput(input_path=str(mixed_tiff_dir)),
            zarr_dir=str(tmp_path),
        )


def test_folder_of_image_folders_raises(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    root_dir = tmp_path / "root"
    for name in ("a", "b"):
        shutil.copytree(example_bd_dataset.tiff_dir, root_dir / name)

    with pytest.raises(ValueError, match="outside its direct subfolders"):
        fcf_bd_converter(
            input_parameters=TiffInput(input_path=str(root_dir)), zarr_dir=str(tmp_path)
        )


def test_tiff_folder_without_tiffs_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="No TIFF files found"):
        fcf_bd_converter(
            input_parameters=TiffInput(input_path=str(tmp_path)), zarr_dir=str(tmp_path)
        )


@pytest.mark.parametrize(
    ("name", "error"),
    [("recording.fcs", "neither a .cvw file nor a folder"), ("empty", "No .cvw")],
)
def test_cvw_input_without_cvw_files_raises(tmp_path: Path, name: str, error: str):
    input_path = tmp_path / name
    if input_path.suffix:
        input_path.touch()
    else:
        input_path.mkdir()

    with pytest.raises((ValueError, FileNotFoundError), match=error):
        fcf_bd_converter(
            input_parameters=CvwInput(input_path=str(input_path)),
            zarr_dir=str(tmp_path),
        )


def test_cvw_files_with_same_zarr_name_raise(tmp_path: Path):
    cvw_dir = tmp_path / "recordings"
    cvw_dir.mkdir()
    for name in ("Demo recording.cvw", "Demo_recording.cvw"):
        (cvw_dir / name).touch()

    with pytest.raises(ValueError, match="same OME-Zarr names"):
        fcf_bd_converter(
            input_parameters=CvwInput(input_path=str(cvw_dir)), zarr_dir=str(tmp_path)
        )


def test_single_channel_tiffs_raise(tmp_path: Path, make_tiff: Callable[..., Path]):
    tiff_dir = tmp_path / "tiffs"
    for i in range(2):
        make_tiff(f"tiffs/00000000/img_{i:08d}.tif", shape=(1, 20, 30))

    with pytest.raises(ValueError, match="only contains one channel"):
        fcf_bd_converter(
            input_parameters=TiffInput(input_path=str(tiff_dir)),
            zarr_dir=str(tmp_path),
        )


def test_image_with_unexpected_shape_raises(make_tiff: Callable[..., Path]):
    layout = MosaicLayout(
        shapes=[ImageShape(y=10, x=10)],
        pixel_size=PixelSize(y=1.0, x=1.0),
        channel_labels=("a", "b"),
        parameters=MosaicParameters(target_chunk_size=10),
    )
    # The image read is shorter than the shape recorded in the layout
    source = MosaicSource(
        zarr_name="mosaic",
        layout=layout,
        event_indices=[0],
        reader=_TiffFiles({0: make_tiff("short.tif", shape=(2, 9, 10))}),
        fcs_events=None,
    )

    with pytest.raises(ValueError, match="expected"):
        _write_mosaic(
            zarr.zeros((2, 10, 10)),
            source,
            block_size=layout.chunk,
            add_z_singleton=False,
            dtype="float32",
            histogram=FovHistogram(layout.channel_labels, "float32"),
        )


def test_zarr_name_from_folder_with_spaces(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    tiff_dir = tmp_path / "Demo recording"
    shutil.copytree(example_bd_dataset.tiff_dir, tiff_dir)

    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(tiff_dir)),
        zarr_dir=str(tmp_path),
    )

    zarr_url = result["image_list_updates"][0]["zarr_url"]
    assert zarr_url == str(tmp_path / "Demo_recording.ome.zarr")


def test_converter_writes_fcs_events_table(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(
            input_path=str(example_bd_dataset.tiff_dir),
            fcs_file_path=str(example_bd_dataset.fcs_path),
        ),
        zarr_dir=str(tmp_path),
    )
    ome_zarr = open_ome_zarr_container(result["image_list_updates"][0]["zarr_url"])

    assert "fcs_events" in ome_zarr.list_tables()
    table = ome_zarr.get_feature_table("fcs_events")
    df = table.dataframe

    # Raw parameter names are kept, not sanitized
    fcs = flowio.FlowData(example_bd_dataset.fcs_path, only_text=True)
    assert list(df.columns) == fcs.pnn_labels
    # Integer parameters as uint32, the others as float32
    integer = {"PhaseOffset", "WaveformPresent"}
    assert {c: df[c].dtype for c in df.columns} == {
        c: np.uint32 if c in integer else np.float32 for c in df.columns
    }

    # One row per event, indexed like the FOV ROIs
    rois = ome_zarr.get_roi_table("FOV_ROI_table").rois()
    assert df.index.name == "event_index"
    assert [str(i) for i in df.index] == [roi.name for roi in rois]

    # Raw values of event 1 in the full FCS export
    expected = example_bd_dataset.fcs_event_1
    assert df.loc[1, "Size (FSC)"] == expected["Size (FSC)"]
    assert df.loc[1, "SpectralEventWidth"] == expected["SpectralEventWidth"]
    assert df.loc[1, "Time"] == pytest.approx(expected["Time"])
    assert df.loc[1, "PhaseOffset"] == expected["PhaseOffset"]
    assert df.loc[1, "WaveformPresent"] == expected["WaveformPresent"]


def test_converter_writes_fcs_metadata(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    fcs_path = example_bd_dataset.fcs_path
    result = fcf_bd_converter(
        input_parameters=TiffInput(
            input_path=str(example_bd_dataset.tiff_dir),
            fcs_file_path=str(fcs_path),
        ),
        zarr_dir=str(tmp_path),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]

    # BD metadata and all TEXT keywords, unchanged, in the table metadata
    ome_zarr = open_ome_zarr_container(zarr_url)
    table = ome_zarr.get_table_as("fcs_events", FcsEventsTable)
    assert table.meta.recording == example_bd_dataset.recording
    assert table.meta.fcs_text == flowio.FlowData(fcs_path, only_text=True).text


def test_converter_without_bd_fcs_metadata_raises(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    # Same events, with only the keywords written by flowio
    fcs = flowio.FlowData(example_bd_dataset.fcs_path)
    fcs_path = tmp_path / "plain.fcs"
    with open(fcs_path, "wb") as fh:
        flowio.create_fcs(fh, fcs.as_array(preprocess=False).ravel(), fcs.pnn_labels)

    with pytest.raises(ValueError, match="Not a BD FACSChorus FCS file"):
        fcf_bd_converter(
            input_parameters=TiffInput(
                input_path=str(example_bd_dataset.tiff_dir),
                fcs_file_path=str(fcs_path),
            ),
            zarr_dir=str(tmp_path),
        )


@pytest.fixture
def tiffs_without_event_1(tmp_path: Path, example_bd_dataset: ExampleBDDataset) -> Path:
    """Copy of the example TIFFs, without the TIFF of event 1."""
    tiff_dir = tmp_path / "tiffs"
    shutil.copytree(example_bd_dataset.tiff_dir, tiff_dir)
    (tiff_path,) = tiff_dir.glob("*/*_00000001.tif*")
    tiff_path.unlink()
    return tiff_dir


def _write_fcs_with_waveforms(
    fcs_path: Path, out_path: Path, waveform_present: list[int]
) -> None:
    """Copy of an FCS file, with these WaveformPresent values."""
    fcs = flowio.FlowData(fcs_path)
    events = np.frombuffer(fcs.events, dtype=np.float32).reshape(-1, fcs.channel_count)
    events = events.copy()
    events[:, fcs.pnn_labels.index("WaveformPresent")] = np.array(
        waveform_present, dtype=np.uint32
    ).view(np.float32)
    with open(out_path, "wb") as fh:
        flowio.create_fcs(fh, events.ravel(), fcs.pnn_labels, metadata_dict=fcs.text)


def test_events_without_tiff_are_skipped(
    tmp_path: Path,
    example_bd_dataset: ExampleBDDataset,
    tiffs_without_event_1: Path,
    caplog: pytest.LogCaptureFixture,
):
    fcs_path = tmp_path / "events.fcs"
    _write_fcs_with_waveforms(example_bd_dataset.fcs_path, fcs_path, [1, 0, 1, 1])

    # The first 3 events with an image
    result = fcf_bd_converter(
        input_parameters=TiffInput(
            input_path=str(tiffs_without_event_1), fcs_file_path=str(fcs_path)
        ),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=EXAMPLE_MOSAIC, convert_first_n_events=3
        ),
    )

    # ROIs are named after the event index, all events are in the FCS table
    ome_zarr = open_ome_zarr_container(result["image_list_updates"][0]["zarr_url"])
    rois = ome_zarr.get_roi_table("FOV_ROI_table").rois()
    assert [roi.name for roi in rois] == ["0", "2", "3"]
    assert len(ome_zarr.get_feature_table("fcs_events").dataframe) == 4
    assert "events [1] have no image" in caplog.text


def test_missing_tiff_of_event_with_waveform_raises(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset, tiffs_without_event_1: Path
):
    # Event 1 has a waveform in the FCS file, so it should have a TIFF
    with pytest.raises(ValueError, match=r"Events \[1\] .* do not match its FCS"):
        fcf_bd_converter(
            input_parameters=TiffInput(
                input_path=str(tiffs_without_event_1),
                fcs_file_path=str(example_bd_dataset.fcs_path),
            ),
            zarr_dir=str(tmp_path),
        )


def test_converter_without_fcs_warns_and_writes_no_fcs_table(
    tmp_path: Path,
    example_bd_dataset: ExampleBDDataset,
    caplog: pytest.LogCaptureFixture,
):
    result = fcf_bd_converter(
        input_parameters=TiffInput(input_path=str(example_bd_dataset.tiff_dir)),
        zarr_dir=str(tmp_path),
    )
    ome_zarr = open_ome_zarr_container(result["image_list_updates"][0]["zarr_url"])
    assert "fcs_events" not in ome_zarr.list_tables()
    assert "No FCS file given" in caplog.text


def test_strict_mode_without_fcs_raises(
    tmp_path: Path, example_bd_dataset: ExampleBDDataset
):
    with pytest.raises(FileNotFoundError, match="No FCS file given"):
        fcf_bd_converter(
            input_parameters=TiffInput(input_path=str(example_bd_dataset.tiff_dir)),
            zarr_dir=str(tmp_path),
            advanced_parameters=AdvancedBDConverterParameters(strict_mode=True),
        )


def test_missing_fcs_file_raises(tmp_path: Path, example_bd_dataset: ExampleBDDataset):
    with pytest.raises(FileNotFoundError, match="not found"):
        fcf_bd_converter(
            input_parameters=TiffInput(
                input_path=str(example_bd_dataset.tiff_dir),
                fcs_file_path=str(tmp_path / "missing.fcs"),
            ),
            zarr_dir=str(tmp_path),
        )


def test_fcs_file_found_next_to_cvw(tmp_path: Path):
    cvw_path = tmp_path / "recording.cvw"
    cvw_path.touch()
    (tmp_path / "recording.fcs").touch()

    fcs_path = MosaicSource._fcs_file_next_to(cvw_path, strict_mode=True)
    assert fcs_path == tmp_path / "recording.fcs"


def test_cvw_without_fcs_next_to_it_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    cvw_path = tmp_path / "recording.cvw"

    assert MosaicSource._fcs_file_next_to(cvw_path, strict_mode=False) is None
    assert "No FCS file found next to" in caplog.text


@pytest.mark.parametrize("input_folder", [True, False], ids=["folder", "file"])
def test_recording_without_images_is_skipped(
    tmp_path: Path,
    make_index_only_cvw: Callable[..., Path],
    caplog: pytest.LogCaptureFixture,
    input_folder: bool,
):
    # A single empty recording, or a folder with only it: skipped, nothing is left
    cvw_path = make_index_only_cvw("cvw/empty.cvw", [])
    input_path = cvw_path.parent if input_folder else cvw_path

    with pytest.raises(ValueError, match="No images to convert"):
        fcf_bd_converter(
            input_parameters=CvwInput(input_path=str(input_path)),
            zarr_dir=str(tmp_path),
        )
    assert "empty.cvw has no images, it is skipped" in caplog.text
