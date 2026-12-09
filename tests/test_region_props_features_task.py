import itertools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from ngio import PixelSize, Roi, open_ome_zarr_container
from skimage import measure

from fcf_ome_zarr.converters.utils import (
    AdvancedBDConverterParameters,
    MosaicParameters,
    OutputParameters,
)
from fcf_ome_zarr.region_props_features_task import (
    INTENSITY_PROPERTIES,
    _LabelToEvent,
    region_props_features_task,
)
from fcf_ome_zarr.threshold_segmentation_task import threshold_segmentation_task
from tests.example_data import (
    BD_CHANNEL_LABELS,
    BD_S8_FCS_PATH,
    EXAMPLE_MOSAIC,
    convert_bd_s8,
)

LABEL_NAME = "LightLoss_Imaging_thresholded"
TABLE_NAME = "region_props_features"
ERRORS_TABLE_NAME = "region_props_features_segmentation_errors"


@pytest.fixture(
    params=[
        AdvancedBDConverterParameters(mosaic=EXAMPLE_MOSAIC),
        AdvancedBDConverterParameters(
            mosaic=EXAMPLE_MOSAIC, output=OutputParameters(add_z_singleton=True)
        ),
        # Chunks of 2 x 1 tiles: several FOVs per block, and several blocks
        AdvancedBDConverterParameters(
            mosaic=MosaicParameters(layout="row", target_chunk_size=150)
        ),
    ],
    ids=["yx", "z_singleton", "two_fovs_per_chunk"],
)
def zarr_url(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    """OME-Zarr from the BD converter, segmented by the threshold segmentation."""
    zarr_url = convert_bd_s8(tmp_path, advanced_parameters=request.param)
    threshold_segmentation_task(zarr_url=zarr_url)
    return zarr_url


def test_columns_named_by_channel(zarr_url: str):
    region_props_features_task(zarr_url=zarr_url, label_image_name=LABEL_NAME)

    df = open_ome_zarr_container(zarr_url).get_feature_table(TABLE_NAME).dataframe
    assert df.index.name == "label"
    expected = {
        f"{prop}-{channel}"
        for prop in INTENSITY_PROPERTIES
        for channel in BD_CHANNEL_LABELS
    }
    assert expected <= set(df.columns)
    # No leftover intensity columns suffixed with the channel index
    leftover = {
        f"{prop}-{i}"
        for prop in INTENSITY_PROPERTIES
        for i in range(len(BD_CHANNEL_LABELS))
    }
    assert not leftover & set(df.columns)

    # BD-like features: one column per channel, or per channel pair
    pairs = list(itertools.combinations(BD_CHANNEL_LABELS, 2))
    fluo_pairs = list(itertools.combinations(BD_CHANNEL_LABELS[3:], 2))
    bd_columns = {
        f"{prop}-{channel}"
        for prop in ("intensity_total", "centroid_weighted_delta", "radial_moment")
        for channel in BD_CHANNEL_LABELS
    }
    bd_columns |= {f"delta_com-{a}-{b}" for a, b in pairs}
    bd_columns |= {f"correlation-{a}-{b}" for a, b in fluo_pairs}
    assert bd_columns | {"axis_ratio"} <= set(df.columns)
    assert len([col for col in df.columns if col.startswith("correlation-")]) == 3


def test_features_match_image(zarr_url: str):
    """One row per object, with features computed on the image.

    Morphology features are in physical units, from the (y, x) pixel size.
    """
    region_props_features_task(zarr_url=zarr_url, label_image_name=LABEL_NAME)

    ome_zarr = open_ome_zarr_container(zarr_url)
    df = ome_zarr.get_feature_table(TABLE_NAME).dataframe
    image_ngio = ome_zarr.get_image()
    image = image_ngio.get_as_numpy(axes_order="yxc")
    pixel_size = np.array([image_ngio.pixel_size.y, image_ngio.pixel_size.x])
    label = ome_zarr.get_label(LABEL_NAME).get_as_numpy(axes_order="yx")

    label_ids = sorted(set(np.unique(label).tolist()) - {0})
    assert len(label_ids) > 0
    assert sorted(df.index.astype(int).tolist()) == label_ids

    for label_id in label_ids:
        mask = label == label_id
        row = df.loc[df.index.astype(int) == label_id].iloc[0]
        assert row["area"] == pytest.approx(mask.sum() * pixel_size.prod())
        # Major axis from the physical pixel coordinates. With anisotropic
        # pixels, this also checks the (y, x) order of the spacing
        coords = np.argwhere(mask) * pixel_size
        variance = np.linalg.eigvalsh(np.cov(coords.T, bias=True)).max()
        assert row["axis_major_length"] == pytest.approx(4 * np.sqrt(variance))
        assert row["axis_ratio"] == pytest.approx(
            row["axis_minor_length"] / row["axis_major_length"]
        )
        # Weighted centroids from skimage, in physical units
        region = measure.regionprops(
            mask.astype(int),
            intensity_image=image,
            spacing=pixel_size,
        )[0]
        centroids = np.asarray(region.centroid_weighted_local).T  # (C, yx)
        a, b = BD_CHANNEL_LABELS[0], BD_CHANNEL_LABELS[3]
        assert row[f"delta_com-{a}-{b}"] == pytest.approx(
            np.linalg.norm(centroids[0] - centroids[3]), rel=1e-4
        )
        pixels = image[mask].astype(np.float64)  # (N, C)
        for c, channel in enumerate(BD_CHANNEL_LABELS):
            assert row[f"intensity_mean-{channel}"] == pytest.approx(
                pixels[:, c].mean(), rel=1e-5, abs=1e-9
            )
            assert row[f"intensity_max-{channel}"] == pytest.approx(
                pixels[:, c].max(), rel=1e-5, abs=1e-9
            )
            assert row[f"intensity_min-{channel}"] == pytest.approx(
                pixels[:, c].min(), rel=1e-5, abs=1e-9
            )
            assert row[f"intensity_median-{channel}"] == pytest.approx(
                np.median(pixels[:, c]), rel=1e-5, abs=1e-9
            )
            assert row[f"intensity_total-{channel}"] == pytest.approx(
                pixels[:, c].sum(), rel=1e-5, abs=1e-9
            )
            assert row[f"centroid_weighted_delta-{channel}"] == pytest.approx(
                np.linalg.norm(centroids[c] - region.centroid_local), rel=1e-4
            )


@pytest.fixture
def write_cells(tmp_path: Path) -> Callable[[np.ndarray], str]:
    """Factory writing a "cells" label image into a new OME-Zarr, 2 x 2 FOVs.

    FOV (y, x) extents: 0 -> [0:41, 0:104], 1 -> [0:73, 104:208],
    2 -> [73:142, 0:104], 3 -> [73:146, 104:208]. Each FOV is its own block.
    """

    def _write_cells(label_img: np.ndarray) -> str:
        zarr_url = convert_bd_s8(
            tmp_path,
            fcs_file_path=BD_S8_FCS_PATH,
            advanced_parameters=AdvancedBDConverterParameters(mosaic=EXAMPLE_MOSAIC),
        )
        label = open_ome_zarr_container(zarr_url).derive_label(name="cells")
        label.set_array(label_img)
        label.consolidate()
        return zarr_url

    return _write_cells


def test_event_index(write_cells: Callable[[np.ndarray], str]):
    """Each label is linked to the event of the FOV it lies in."""
    label_img = np.zeros((146, 208), dtype=np.uint32)
    label_img[10:20, 10:20] = 5
    label_img[10:20, 150:160] = 3
    label_img[100:110, 150:160] = 2
    label_img[120:125, 120:125] = 7
    zarr_url = write_cells(label_img)

    region_props_features_task(zarr_url=zarr_url, label_image_name="cells")

    ome_zarr = open_ome_zarr_container(zarr_url)
    df = ome_zarr.get_feature_table(TABLE_NAME).dataframe
    assert dict(zip(df.index, df["event_index"], strict=True)) == {
        5: 0,
        3: 1,
        2: 3,
        7: 3,
    }
    assert ome_zarr.get_feature_table(ERRORS_TABLE_NAME).dataframe.empty


def test_segmentation_errors(
    write_cells: Callable[[np.ndarray], str], caplog: pytest.LogCaptureFixture
):
    """Labels not within a single FOV are moved to the errors table."""
    label_img = np.zeros((146, 208), dtype=np.uint32)
    label_img[10:20, 150:160] = 5  # Within FOV 1
    label_img[30:40, 100:110] = 1  # Across FOVs 0 and 1, and their blocks
    label_img[30:50, 10:20] = 4  # In FOV 0 and the padding below it
    label_img[45:50, 50:60] = 6  # Only in the padding below FOV 0
    zarr_url = write_cells(label_img)

    region_props_features_task(zarr_url=zarr_url, label_image_name="cells")

    ome_zarr = open_ome_zarr_container(zarr_url)
    df = ome_zarr.get_feature_table(TABLE_NAME).dataframe
    assert df.index.tolist() == [5]
    errors = ome_zarr.get_feature_table(ERRORS_TABLE_NAME).dataframe
    assert errors.to_dict("index") == {
        1: {"n_fovs": 2, "outside_fovs": False},
        4: {"n_fovs": 1, "outside_fovs": True},
        6: {"n_fovs": 0, "outside_fovs": True},
    }
    assert "3 labels of cells are not within a single FOV" in caplog.text

    with pytest.raises(ValueError, match="not within a single FOV"):
        region_props_features_task(
            zarr_url=zarr_url, label_image_name="cells", strict=True
        )


def test_fov_across_blocks():
    """A FOV sticking out of its block is rejected, not sliced."""
    pixel_size = PixelSize(x=1.0, y=1.0, z=1.0)
    fov = Roi.from_values(
        slices={"y": slice(0, 10), "x": slice(5, 15)}, name="0", space="pixel"
    )
    block = Roi.from_values(
        slices={"y": slice(0, 10), "x": slice(0, 10)}, name=None, space="pixel"
    )
    label_to_event = _LabelToEvent.from_rois([fov], pixel_size)

    with pytest.raises(ValueError, match="not entirely within a block"):
        label_to_event.add_block(np.zeros((10, 10), dtype=np.uint32), block)


def test_no_overwrite(zarr_url: str):
    region_props_features_task(zarr_url=zarr_url, label_image_name=LABEL_NAME)
    with pytest.raises(FileExistsError):
        region_props_features_task(
            zarr_url=zarr_url, label_image_name=LABEL_NAME, overwrite=False
        )
