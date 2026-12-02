from collections.abc import Callable

import pytest
from ngio import open_ome_zarr_container

from fcf_ome_zarr.chunk_roi_table_task import chunk_roi_table_task
from fcf_ome_zarr.converters.utils import MosaicParameters


def _roi_boxes_px(zarr_url: str, table_name: str) -> list[tuple[int, int, int, int]]:
    """(y_start, y_end, x_start, x_end) in pixels of each ROI of the table."""
    ome_zarr = open_ome_zarr_container(zarr_url)
    pixel_size = ome_zarr.get_image().pixel_size
    boxes = []
    for roi in ome_zarr.get_roi_table(table_name).rois():
        slices = roi.to_slicing_dict(pixel_size)
        y, x = slices["y"], slices["x"]
        boxes.append((round(y.start), round(y.stop), round(x.start), round(x.stop)))
    return boxes


# The S8 mosaic is 146 x 208 px, made of 2 x 2 tiles of 73 x 104 px
@pytest.mark.parametrize(
    ("mosaic", "chunks_per_roi_side", "table_name", "expected"),
    [
        # Chunks of one tile
        (
            MosaicParameters(layout="row", target_chunk_size=1),
            1,
            "chunk_ROI_table_1x1",
            [
                (0, 73, 0, 104),
                (0, 73, 104, 208),
                (73, 146, 0, 104),
                (73, 146, 104, 208),
            ],
        ),
        # Shards of 2 x 2 one tile chunks are used instead of the chunks
        (
            MosaicParameters(layout="row", target_chunk_size=1, chunks_per_shard=2),
            1,
            "shard_ROI_table_1x1",
            [(0, 146, 0, 208)],
        ),
        # Chunks of 2 x 1 tiles, 2 x 2 chunks per ROI, clipped to the image
        (
            MosaicParameters(layout="row", target_chunk_size=150),
            2,
            "chunk_ROI_table_2x2",
            [(0, 146, 0, 208)],
        ),
    ],
)
def test_chunk_roi_table(
    convert_bd_s8: Callable[..., str],
    mosaic: MosaicParameters,
    chunks_per_roi_side: int,
    table_name: str,
    expected: list[tuple[int, int, int, int]],
):
    zarr_url = convert_bd_s8(mosaic=mosaic)
    chunk_roi_table_task(zarr_url=zarr_url, chunks_per_roi_side=chunks_per_roi_side)
    assert _roi_boxes_px(zarr_url, table_name) == expected


def test_explicit_table_name(convert_bd_s8: Callable[..., str]):
    zarr_url = convert_bd_s8()
    chunk_roi_table_task(zarr_url=zarr_url, table_name="my_ROI_table")
    tables = open_ome_zarr_container(zarr_url).list_tables()
    assert "my_ROI_table" in tables
    assert "chunk_ROI_table_1x1" not in tables
