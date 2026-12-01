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


def make_layout(
    shapes: list[tuple[int, int]],
    pixel_size: tuple[float, float] = (1.0, 1.0),
    **mosaic,
) -> MosaicLayout:
    """Single channel layout; other keyword arguments are mosaic parameters."""
    return MosaicLayout(
        shapes=[ImageShape(*shape) for shape in shapes],
        pixel_size=PixelSize(*pixel_size),
        channel_labels=("channel_0",),
        parameters=MosaicParameters(**mosaic),
    )


def aligned_grid_shape(n_images: int, tile: tuple[int, int]) -> tuple[int, int]:
    """(n_rows, n_cols) of an aligned layout of n_images images of the tile size."""
    layout = make_layout([tile] * n_images, layout="aligned")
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
def test_aligned_grid_shape_balances_mosaic_aspect(
    n_images: int, tile: tuple[int, int], n_rows: int, n_cols: int
):
    assert aligned_grid_shape(n_images, tile) == (n_rows, n_cols)


@pytest.mark.parametrize("tile", [(10, 10), (10, 40), (40, 10), (73, 104)])
def test_aligned_grid_fits_all_images_without_empty_row(tile: tuple[int, int]):
    for n_images in range(1, 30):
        n_rows, n_cols = aligned_grid_shape(n_images, tile)
        assert n_rows * n_cols >= n_images, n_images
        assert (n_rows - 1) * n_cols < n_images, n_images


def test_aligned_images_fill_tiles_row_by_row():
    # Tile is the max shape along each axis, the grid is 2 x 2
    shapes = [(5, 10), (8, 6), (3, 3)]
    layout = make_layout(shapes, layout="aligned")

    assert layout.shapes == tuple(shapes)
    assert layout.origins == ((0, 0), (0, 10), (8, 0))
    assert layout.size == (16, 20)


@pytest.mark.parametrize(
    "tile, chunk_side, expected",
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
def test_aligned_chunks_are_closest_whole_tiles(
    tile: tuple[int, int], chunk_side: int, expected: tuple[int, int]
):
    layout = make_layout([tile], layout="aligned", chunk_side=chunk_side)
    assert layout.chunk == expected


@pytest.mark.parametrize(
    "chunks_per_shard_side, expected",
    [(None, None), (1, (492, 520)), (3, (1476, 1560))],
)
def test_shards_are_n_by_n_chunks(
    chunks_per_shard_side: int | None, expected: tuple[int, int] | None
):
    layout = make_layout(
        [(41, 104)],
        layout="aligned",
        chunk_side=512,
        chunks_per_shard_side=chunks_per_shard_side,
    )
    assert layout.shard == expected


def test_layout_without_images_raises():
    with pytest.raises(ValueError, match="No images"):
        make_layout([])


def test_roi_covers_actual_image_extent():
    layout = make_layout([(5, 10), (8, 6)], pixel_size=(0.5, 2.0), layout="aligned")
    roi = layout.get_roi(1)
    slices = {s.axis_name: s for s in roi.slices}

    assert roi.name == "1"
    # Second tile starts at x = 10 px; the image is 8 x 6 px
    assert (slices["y"].start, slices["y"].length) == (0.0, 4.0)
    assert (slices["x"].start, slices["x"].length) == (20.0, 12.0)


def test_read_tiff_metadata_reads_shapes_and_metadata(
    bd_s8_tiff_dir: Path, bd_channel_labels: tuple[str, ...]
):
    tif_paths = sorted(bd_s8_tiff_dir.rglob("*.tif*"))
    metadata = read_tiff_metadata(tif_paths)

    # NOTE: this is hardcoding params from the example data.
    # If the data is changed this should be updated.
    assert metadata.shapes == ((41, 104), (73, 104), (69, 104), (73, 104))
    assert metadata.channel_labels == bd_channel_labels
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
