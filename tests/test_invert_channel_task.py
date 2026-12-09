from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ngio import open_ome_zarr_container

from fcf_ome_zarr.constants import (
    FLOAT_HISTOGRAM_N_BINS,
    FOV_ROI_TABLE,
    UINT16_MAX_INTENSITY,
    WINDOW_PERCENTILES,
)
from fcf_ome_zarr.converters.utils import (
    AdvancedBDConverterParameters,
    MosaicParameters,
    OutputParameters,
)
from fcf_ome_zarr.fcs import FcsEventsTable
from fcf_ome_zarr.invert_channel_task import (
    BackgroundMode,
    CustomBackground,
    MeanBackground,
    MedianBackground,
    PercentileBackground,
    invert,
    invert_channel_task,
)
from tests.example_data import BD_S8_FCS_PATH, convert_bd_s8

CHANNEL = "LightLoss_Imaging"


@pytest.fixture(params=["float32", "uint16"])
def zarr_url(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    """OME-Zarr produced by the BD converter from the example data."""
    return convert_bd_s8(
        tmp_path,
        fcs_file_path=BD_S8_FCS_PATH,
        advanced_parameters=AdvancedBDConverterParameters(
            output=OutputParameters(dtype=request.param)
        ),
    )


def _channel(zarr_url: str, label: str) -> np.ndarray:
    image = open_ome_zarr_container(zarr_url).get_image()
    return image.get_as_numpy(channel_selection=label, axes_order="yx")


def _fov_pixels(zarr_url: str, label: str) -> np.ndarray:
    """All pixels of a channel inside the FOVs, without the padding."""
    ome_zarr = open_ome_zarr_container(zarr_url)
    image = ome_zarr.get_image()
    rois = ome_zarr.get_roi_table(FOV_ROI_TABLE).rois()
    return np.concatenate(
        [image.get_roi_as_numpy(r, channel_selection=label).ravel() for r in rois]
    )


def _float_bin_width(pixels: np.ndarray) -> float:
    """Histogram bin width: 0 (exact) for uint16, one float32 bin otherwise."""
    if pixels.dtype == np.uint16:
        return 0.0
    return 2 * UINT16_MAX_INTENSITY / FLOAT_HISTOGRAM_N_BINS


def test_invert():
    floats = np.array([0.5, 1.0, 1.5], dtype=np.float32)
    np.testing.assert_array_equal(invert(floats, 1.0), [0.5, 0.0, 0.0])
    assert invert(floats, 1.0).dtype == np.float32

    uints = np.array([100, 200, 300], dtype=np.uint16)
    np.testing.assert_array_equal(invert(uints, 250.4), [150, 50, 0])
    assert invert(uints, 250.4).dtype == np.uint16


def test_float32_and_uint16_match(tmp_path: Path):
    float_url = convert_bd_s8(
        tmp_path / "float32",
        advanced_parameters=AdvancedBDConverterParameters(
            output=OutputParameters(dtype="float32")
        ),
    )
    uint_url = convert_bd_s8(
        tmp_path / "uint16",
        advanced_parameters=AdvancedBDConverterParameters(
            output=OutputParameters(dtype="uint16")
        ),
    )
    invert_channel_task(zarr_url=float_url, channel_label=CHANNEL)
    invert_channel_task(zarr_url=uint_url, channel_label=CHANNEL)

    inverted = _channel(float_url, f"{CHANNEL}_inv")
    assert inverted.max() > 0
    # uint16 = round(float * scale); c and x each round by up to 0.5, and the
    # float32 c is up to one histogram bin below the median
    scale = np.iinfo(np.uint16).max / UINT16_MAX_INTENSITY
    bin_width = 2 * UINT16_MAX_INTENSITY / FLOAT_HISTOGRAM_N_BINS
    np.testing.assert_allclose(
        _channel(uint_url, f"{CHANNEL}_inv") / scale,
        inverted,
        rtol=0,
        atol=2 / scale + bin_width,
    )


def test_padding_stays_zero(zarr_url: str):
    invert_channel_task(zarr_url=zarr_url, channel_label=CHANNEL)

    ome_zarr = open_ome_zarr_container(zarr_url)
    image = ome_zarr.get_image()
    in_fov = np.zeros(image.shape[-2:], dtype=bool)
    for roi in ome_zarr.get_roi_table(FOV_ROI_TABLE).rois():
        s = roi.to_slicing_dict(image.pixel_size)
        y = slice(round(s["y"].start), round(s["y"].stop))
        x = slice(round(s["x"].start), round(s["x"].stop))
        in_fov[y, x] = True
    # The example FOVs are smaller than the tiles, so the mosaic has padding
    assert not in_fov.all()

    inverted = _channel(zarr_url, f"{CHANNEL}_inv")
    assert (inverted[~in_fov] == 0).all()


def test_metadata_and_tables_kept(zarr_url: str):
    before = open_ome_zarr_container(zarr_url)
    channels = before.get_image().channels_meta.channels
    tables = before.list_tables()
    fcs_text = before.get_table_as("fcs_events", FcsEventsTable).meta.fcs_text

    invert_channel_task(zarr_url=zarr_url, channel_label=CHANNEL)

    after = open_ome_zarr_container(zarr_url)
    *originals, inverted = after.get_image().channels_meta.channels
    assert originals == channels
    assert inverted.label == f"{CHANNEL}_inv"
    assert after.list_tables() == tables
    assert after.get_table_as("fcs_events", FcsEventsTable).meta.fcs_text == fcs_text


@pytest.mark.parametrize(
    "background_mode, expected_background",
    [
        (MedianBackground(), lambda x: np.percentile(x, 50, method="inverted_cdf")),
        (MeanBackground(), np.mean),
        (
            PercentileBackground(value=25),
            lambda x: np.percentile(x, 25, method="inverted_cdf"),
        ),
    ],
    ids=["median", "mean", "percentile"],
)
def test_background_modes_from_fov_pixels(
    zarr_url: str,
    background_mode: BackgroundMode,
    expected_background: Callable[[np.ndarray], Any],
):
    source = _fov_pixels(zarr_url, CHANNEL).astype(np.float64)
    invert_channel_task(
        zarr_url=zarr_url, channel_label=CHANNEL, background_mode=background_mode
    )

    inverted = _fov_pixels(zarr_url, f"{CHANNEL}_inv")
    expected = np.clip(expected_background(source) - source, 0, None)
    # uint16 results are rounded; float32 backgrounds are within one bin
    atol = 0.5 if inverted.dtype == np.uint16 else _float_bin_width(inverted)
    np.testing.assert_allclose(inverted, expected, rtol=0, atol=atol)


def test_custom_background(zarr_url: str):
    source = _fov_pixels(zarr_url, CHANNEL)
    background = source.max()
    invert_channel_task(
        zarr_url=zarr_url,
        channel_label=CHANNEL,
        background_mode=CustomBackground(value=background),
    )

    inverted = _fov_pixels(zarr_url, f"{CHANNEL}_inv")
    np.testing.assert_array_equal(inverted, invert(source, background))


def test_custom_background_out_of_bounds_raises(zarr_url: str):
    value = np.iinfo(np.uint16).max + 1
    with pytest.raises(ValueError, match="outside"):
        invert_channel_task(
            zarr_url=zarr_url,
            channel_label=CHANNEL,
            background_mode=CustomBackground(value=value),
        )


def test_custom_background_not_integer_for_uint16_raises(tmp_path: Path):
    zarr_url = convert_bd_s8(
        tmp_path,
        advanced_parameters=AdvancedBDConverterParameters(
            output=OutputParameters(dtype="uint16")
        ),
    )
    with pytest.raises(ValueError, match="integer"):
        invert_channel_task(
            zarr_url=zarr_url,
            channel_label=CHANNEL,
            background_mode=CustomBackground(value=1.5),
        )


def test_inverted_channel_in_histogram_and_window(zarr_url: str):
    invert_channel_task(zarr_url=zarr_url, channel_label=CHANNEL)

    ome_zarr = open_ome_zarr_container(zarr_url)
    inverted = _fov_pixels(zarr_url, f"{CHANNEL}_inv")
    histogram = ome_zarr.get_table("FOV_histogram_table").dataframe
    assert list(histogram.columns)[-1] == f"{CHANNEL}_inv"
    assert histogram[f"{CHANNEL}_inv"].to_numpy().sum() == inverted.size

    channel = ome_zarr.get_image().channels_meta.channels[-1]
    window = channel.channel_visualisation
    start, end = np.percentile(inverted, WINDOW_PERCENTILES, method="inverted_cdf")
    bin_width = _float_bin_width(inverted)
    assert start - bin_width <= window.start <= start
    assert end - bin_width <= window.end <= end


def test_unknown_label_raises(zarr_url: str):
    with pytest.raises(ValueError, match="not found"):
        invert_channel_task(zarr_url=zarr_url, channel_label="unknown")


def test_existing_inverted_label_raises(zarr_url: str):
    invert_channel_task(zarr_url=zarr_url, channel_label=CHANNEL)
    with pytest.raises(ValueError, match="already exists"):
        invert_channel_task(zarr_url=zarr_url, channel_label=CHANNEL)


def test_sharded_image(tmp_path: Path):
    zarr_url = convert_bd_s8(
        tmp_path,
        advanced_parameters=AdvancedBDConverterParameters(
            mosaic=MosaicParameters(
                layout="row", target_chunk_size=1, chunks_per_shard=2
            )
        ),
    )
    invert_channel_task(zarr_url=zarr_url, channel_label=CHANNEL)

    image = open_ome_zarr_container(zarr_url).get_image()
    shards = image.zarr_array.shards
    assert shards is not None
    # Chunks and shards keep a single channel, as in the input
    assert image.chunks[0] == shards[0] == 1


def test_unsupported_dtype_raises(tmp_path: Path):
    zarr_url = convert_bd_s8(tmp_path)
    int_url = str(tmp_path / "int16.ome.zarr")
    open_ome_zarr_container(zarr_url).derive_image(store=int_url, dtype="int16")
    with pytest.raises(TypeError, match="Cannot invert"):
        invert_channel_task(zarr_url=int_url, channel_label=CHANNEL)


def test_leftover_derived_image_raises(tmp_path: Path):
    zarr_url = convert_bd_s8(tmp_path)
    Path(f"{zarr_url}_inverted").mkdir()
    with pytest.raises(FileExistsError, match="failed run"):
        invert_channel_task(zarr_url=zarr_url, channel_label=CHANNEL)
