from collections.abc import Callable
from pathlib import Path

import pytest

from fcf_ome_zarr.converters.mosaic import (
    ImageShape,
    MosaicLayout,
    PixelSize,
    read_tiff_metadata,
)
from fcf_ome_zarr.converters.utils import MosaicParameters
from tests.example_data import BD_CHANNEL_LABELS, BD_S8_TIFF_DIR


def make_layout(
    shapes: list[tuple[int, int]],
    parameters: MosaicParameters,
    pixel_size: tuple[float, float] = (1.0, 1.0),
) -> MosaicLayout:
    """Single channel layout of images of the given (y, x) shapes."""
    return MosaicLayout(
        shapes=[ImageShape(*shape) for shape in shapes],
        pixel_size=PixelSize(*pixel_size),
        channel_labels=("channel_0",),
        parameters=parameters,
    )


def row_grid_shape(n_images: int, tile: tuple[int, int]) -> tuple[int, int]:
    """(n_rows, n_cols) of a row layout of n_images images of the tile size.

    With one tile per chunk, the tile grid is the chunk grid.
    """
    layout = make_layout(
        [tile] * n_images, MosaicParameters(layout="row", target_chunk_size=1)
    )
    return layout.size.y // tile[0], layout.size.x // tile[1]


@pytest.mark.parametrize(
    "n_images, tile, n_rows, n_cols",
    [
        (1, (10, 10), 1, 1),
        (16, (10, 10), 4, 4),
        (7, (10, 10), 3, 3),
        (16, (10, 40), 8, 2),
        (16, (40, 10), 2, 8),
    ],
)
def test_row_grid_shape_balances_mosaic_aspect(
    n_images: int, tile: tuple[int, int], n_rows: int, n_cols: int
):
    assert row_grid_shape(n_images, tile) == (n_rows, n_cols)


@pytest.mark.parametrize("tile", [(10, 10), (10, 40), (40, 10), (73, 104)])
def test_row_grid_fits_all_images_without_empty_row(tile: tuple[int, int]):
    for n_images in range(1, 30):
        n_rows, n_cols = row_grid_shape(n_images, tile)
        assert n_rows * n_cols >= n_images, n_images
        assert (n_rows - 1) * n_cols < n_images, n_images


def test_row_images_fill_tiles_row_by_row():
    # Tile is the max shape along each axis, one chunk of 2 x 2 tiles
    shapes = [(5, 10), (8, 6), (3, 3)]
    layout = make_layout(shapes, MosaicParameters(layout="row", target_chunk_size=16))

    assert layout.shapes == tuple(shapes)
    assert layout.origins == ((0, 0), (0, 10), (8, 0))
    assert layout.size == (16, 20)


@pytest.mark.parametrize(
    "tile, target_chunk_size, expected",
    [
        # S8 tile: 512 / 41 = 12.5 rounds to 12, 512 / 104 = 4.9 rounds to 5
        ((41, 104), 512, (492, 520)),
        ((73, 104), 2048, (2044, 2080)),
        # Exact multiples are kept
        ((64, 128), 512, (512, 512)),
        # Tiles larger than the target still give one tile
        ((1000, 600), 512, (1000, 600)),
    ],
)
def test_row_chunks_are_closest_whole_tiles(
    tile: tuple[int, int], target_chunk_size: int, expected: tuple[int, int]
):
    layout = make_layout(
        [tile], MosaicParameters(layout="row", target_chunk_size=target_chunk_size)
    )
    assert layout.chunk == expected


@pytest.mark.parametrize(
    "chunks_per_shard, expected",
    [(None, None), (1, (492, 520)), (3, (1476, 1560))],
)
def test_shards_are_n_by_n_chunks(
    chunks_per_shard: int | None, expected: tuple[int, int] | None
):
    layout = make_layout(
        [(41, 104)],
        MosaicParameters(
            layout="row", target_chunk_size=512, chunks_per_shard=chunks_per_shard
        ),
    )
    assert layout.shard == expected


@pytest.mark.parametrize(
    "layout, origins, size",
    [
        # 3 x 2 grid, filled column by column
        ("column", ((0, 0), (10, 0), (20, 0), (0, 10), (10, 10)), (30, 20)),
        # 2 x 3 grid, filled row by row
        ("row", ((0, 0), (0, 10), (0, 20), (10, 0), (10, 10)), (20, 30)),
    ],
)
def test_chunk_grid_order(
    layout: str, origins: tuple[tuple[int, int], ...], size: tuple[int, int]
):
    # One 10 x 10 px image per chunk, 5 chunks
    target_chunk_size = 10 if layout == "column" else 1
    mosaic = make_layout(
        [(10, 10)] * 5,
        MosaicParameters(layout=layout, target_chunk_size=target_chunk_size),
    )

    assert mosaic.origins == origins
    assert mosaic.size == size


def test_column_packs_columns_then_chunks():
    # Chunks of 25 x 20 px hold 2 columns of the 10 px image width
    layout = make_layout(
        [(10, 10), (10, 10), (10, 10), (20, 10), (5, 10), (10, 10)],
        MosaicParameters(layout="column", target_chunk_size=25),
    )

    assert layout.chunk == (25, 20)
    # Image 2 starts a column, image 3 a chunk, image 4 fills its column exactly
    assert layout.origins == ((0, 0), (10, 0), (0, 10), (0, 20), (20, 20), (0, 30))
    # Edge case of 2 chunks: side by side, so the last one has a left neighbour
    assert layout.size == (25, 40)


def test_row_two_chunks_are_stacked():
    # Edge case of 2 chunks: stacked, so the last one has a neighbour above
    layout = make_layout(
        [(10, 10)] * 2, MosaicParameters(layout="row", target_chunk_size=1)
    )

    assert layout.origins == ((0, 0), (10, 0))
    assert layout.size == (20, 10)


def processing_boxes(layout: MosaicLayout) -> list[tuple[int, int, int, int]]:
    """(y0, x0, y1, x1) pixel box of each processing ROI, for a pixel size of 1"""
    boxes = []
    for roi in layout.get_processing_rois():
        s = {s.axis_name: s for s in roi.slices}
        y0, x0 = int(s["y"].start), int(s["x"].start)
        boxes.append((y0, x0, y0 + int(s["y"].length), x0 + int(s["x"].length)))
    return boxes


@pytest.mark.parametrize(
    "layout, min_fill, boxes",
    [
        # 3 chunks of 20 x 20 px; the last one holds 1 of 4 images (fill 0.25).
        # Merged with the chunk on its left, or cropped to its image.
        ("column", 0.75, [(0, 0, 20, 30), (20, 0, 40, 20)]),
        ("column", 0.2, [(0, 0, 20, 20), (20, 0, 40, 20), (0, 20, 10, 30)]),
        # Same with the row layout, merged with the chunk above
        ("row", 0.75, [(0, 0, 30, 20), (0, 20, 20, 40)]),
        ("row", 0.2, [(0, 0, 20, 20), (0, 20, 20, 40), (20, 0, 30, 10)]),
    ],
)
def test_processing_rois_merge_sparse_last_chunk(
    layout: str, min_fill: float, boxes: list[tuple[int, int, int, int]]
):
    mosaic = make_layout(
        [(10, 10)] * 9,
        MosaicParameters(
            layout=layout, target_chunk_size=20, min_last_chunk_fill=min_fill
        ),
    )

    assert processing_boxes(mosaic) == boxes
    assert [roi.name for roi in mosaic.get_processing_rois()] == [
        str(i) for i in range(len(boxes))
    ]


@pytest.mark.parametrize("layout", ["column", "row"])
def test_single_chunk_is_cropped_to_its_images(layout: str):
    mosaic = make_layout(
        [(10, 10)], MosaicParameters(layout=layout, target_chunk_size=20)
    )

    assert processing_boxes(mosaic) == [(0, 0, 10, 10)]


@pytest.mark.parametrize(
    "shapes, match",
    [
        ([(30, 10)], "tallest image height"),
        ([(5, 30)], "image width"),
        ([(5, 10), (5, 12)], "same width"),
    ],
)
def test_column_invalid_images_raise(shapes: list[tuple[int, int]], match: str):
    with pytest.raises(ValueError, match=match):
        make_layout(shapes, MosaicParameters(layout="column", target_chunk_size=25))


def test_layout_without_images_raises():
    with pytest.raises(ValueError, match="No images"):
        make_layout([], MosaicParameters())


def test_roi_covers_actual_image_extent():
    layout = make_layout(
        [(5, 10), (8, 6)], MosaicParameters(layout="row"), pixel_size=(0.5, 2.0)
    )
    roi = layout.get_roi(1)
    slices = {s.axis_name: s for s in roi.slices}

    assert roi.name == "1"
    # Second tile starts at x = 10 px; the image is 8 x 6 px
    assert (slices["y"].start, slices["y"].length) == (0.0, 4.0)
    assert (slices["x"].start, slices["x"].length) == (20.0, 12.0)


def test_read_tiff_metadata_reads_shapes_and_metadata():
    tif_paths = sorted(BD_S8_TIFF_DIR.rglob("*.tif*"))
    metadata = read_tiff_metadata(tif_paths)

    # NOTE: this is hardcoding params from the example data.
    # If the data is changed this should be updated.
    assert metadata.shapes == ((41, 104), (73, 104), (69, 104), (73, 104))
    assert metadata.channel_labels == BD_CHANNEL_LABELS
    # 60 µm / 104 px in x, y/x anisotropy of 1.2 from the resolution tags
    assert metadata.pixel_size == pytest.approx((60 / 104 / 1.2, 60 / 104))


def test_read_tiff_metadata_without_files_raises():
    with pytest.raises(ValueError, match="No TIFF files"):
        read_tiff_metadata([])


def test_read_tiff_metadata_with_mixed_folder_raises(mixed_tiff_dir: Path):
    tif_paths = sorted(mixed_tiff_dir.rglob("*.tif*"))
    with pytest.raises(ValueError, match="mismatching channels"):
        read_tiff_metadata(tif_paths)


def test_read_tiff_metadata_with_mismatching_pixel_size_raises(
    make_tiff: Callable[..., Path],
):
    tif_paths = [
        make_tiff("a.tif", pixel_size=(2.0, 4.0)),
        make_tiff("b.tif", pixel_size=(2.0, 5.0)),
    ]
    with pytest.raises(ValueError, match="mismatching pixel size"):
        read_tiff_metadata(tif_paths)


def test_read_tiff_metadata_without_page_names_uses_default_labels(
    make_tiff: Callable[..., Path],
):
    tif_paths = [make_tiff("a.tif", shape=(3, 20, 30))]
    metadata = read_tiff_metadata(tif_paths)

    assert metadata.channel_labels == ("channel_0", "channel_1", "channel_2")


def test_read_tiff_metadata_sanitizes_page_names(make_tiff: Callable[..., Path]):
    tif_paths = [
        make_tiff(
            "a.tif",
            shape=(3, 20, 30),
            page_names=["SSC (Imaging)", "Imaging_BP/534/46/LP/505", "###"],
        )
    ]
    metadata = read_tiff_metadata(tif_paths)

    # Labels empty after sanitizing fall back to the default label
    assert metadata.channel_labels == (
        "SSC_Imaging",
        "Imaging_BP_534_46_LP_505",
        "channel_2",
    )


def test_read_tiff_metadata_with_colliding_page_names_raises(
    make_tiff: Callable[..., Path],
):
    tif_paths = [
        make_tiff(
            "a.tif",
            shape=(2, 20, 30),
            page_names=["SSC (Imaging)", "SSC_Imaging"],
        )
    ]
    with pytest.raises(ValueError, match="both sanitized to 'SSC_Imaging'"):
        read_tiff_metadata(tif_paths)
