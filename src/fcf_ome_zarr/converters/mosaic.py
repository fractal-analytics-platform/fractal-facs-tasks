"""Mosaic layout shared by the converters."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import tifffile
from ngio import Roi, RoiSlice

from fcf_ome_zarr.converters.utils import MosaicParameters
from fcf_ome_zarr.utils import sanitize_string


# Might shadow PixelSize from ngio if not careful, keep for now
class PixelSize(NamedTuple):
    """Pixel size of the image in micrometers"""

    y: float
    x: float


class ImageShape(NamedTuple):
    """(y, x) shape of one image of the mosaic, in pixels"""

    y: int
    x: int


class _TileSize(NamedTuple):
    """Tile size of the row layout, equal to the max (y, x) shape of all images"""

    y: int
    x: int


class MosaicSize(NamedTuple):
    """Size of the mosaic OME-Zarr in pixels"""

    y: int
    x: int


class _ChunkPosition(NamedTuple):
    """Index of the chunk holding an image, and the image (y, x) origin within it"""

    chunk: int
    y: int
    x: int


class MosaicLayout:
    """Position of each image in the mosaic, and the chunk and shard shapes.

    The images fill the chunks one at a time, and the chunks fill a grid that is as
    square as possible, so that at most the last chunk is partly empty. The
    "column" layout fills both column by column, the "row" layout row by row.
    Every chunk holds only whole images. Shards group n x n chunks for storage only.

    Attributes:
        shapes: (y, x) shape of each image, in image order.
        pixel_size: (y, x) pixel size in micrometers, shared by all images.
        channel_labels: Channel labels, shared by all images.
        chunk: (y, x) chunk shape, in pixels.
        shard: (y, x) shard shape in pixels, or None without sharding.
        origins: (y, x) origin of each image in the mosaic in pixels, in image order.
        size: Total (y, x) size of the mosaic, in pixels.
    """

    def __init__(
        self,
        shapes: Sequence[ImageShape],
        pixel_size: PixelSize,
        channel_labels: tuple[str, ...],
        parameters: MosaicParameters,
    ) -> None:
        """Place the images as set by `parameters`.

        Args:
            shapes: (y, x) shape of each image, in image order.
            pixel_size: (y, x) pixel size in micrometers, shared by all images.
            channel_labels: Channel labels, shared by all images.
            parameters: Mosaic parameters of the converter.
        """
        if not shapes:
            raise ValueError("No images to place in the mosaic")
        self.shapes = tuple(shapes)
        self.pixel_size = pixel_size
        self.channel_labels = channel_labels

        match parameters.layout:
            case "column":
                positions, self.chunk = self._fill_chunks_column(
                    parameters.target_chunk_size
                )
            case "row":
                positions, self.chunk = self._fill_chunks_row(
                    parameters.target_chunk_size
                )

        n = parameters.chunks_per_shard
        self.shard = None if n is None else (n * self.chunk[0], n * self.chunk[1])
        self.origins, self.size = self._place_chunks(positions, parameters.layout)

    @property
    def n_images(self) -> int:
        """Number of images in the mosaic"""
        return len(self.shapes)

    @property
    def n_channels(self) -> int:
        """Number of channels of the mosaic"""
        return len(self.channel_labels)

    def get_roi(self, i: int) -> Roi:
        """ROI named `str(i)` covering the actual extent of image `i`"""
        y0, x0 = self.origins[i]
        shape = self.shapes[i]
        pixel_size = self.pixel_size
        slices = (
            RoiSlice(
                axis_name="x", start=x0 * pixel_size.x, length=shape.x * pixel_size.x
            ),
            RoiSlice(
                axis_name="y", start=y0 * pixel_size.y, length=shape.y * pixel_size.y
            ),
        )
        return Roi(name=str(i), slices=slices, space="world")

    def _fill_chunks_row(
        self, target_chunk_size: int
    ) -> tuple[list[_ChunkPosition], tuple[int, int]]:
        """One image per tile, with tiles of the largest image shape.

        Chunks are the whole number of tiles closest to `target_chunk_size` pixels along
        each axis (at least one). In image order, images fill the tiles of a chunk
        row by row, from the top left corner of each tile, then the next chunk.

        Returns:
            The chunk position of each image, and the chunk shape.
        """
        tile = _TileSize(
            y=max(s.y for s in self.shapes), x=max(s.x for s in self.shapes)
        )
        tiles_y = max(1, round(target_chunk_size / tile.y))
        tiles_x = max(1, round(target_chunk_size / tile.x))
        positions = []
        for i in range(self.n_images):
            chunk_i, tile_i = divmod(i, tiles_y * tiles_x)
            row, col = divmod(tile_i, tiles_x)
            positions.append(_ChunkPosition(chunk_i, row * tile.y, col * tile.x))
        return positions, (tiles_y * tile.y, tiles_x * tile.x)

    def _fill_chunks_column(
        self, target_chunk_size: int
    ) -> tuple[list[_ChunkPosition], tuple[int, int]]:
        """Images stacked top to bottom in columns, with whole columns in each chunk.

        Chunks are `target_chunk_size` pixels high, and hold as many columns of the
        image width as fit in `target_chunk_size`. In image order, each image goes
        below the previous one, or at the top of the next column if it doesn't fit.
        After the last column of a chunk, the next chunk starts.

        Returns:
            The chunk position of each image, and the chunk shape.
        """
        widths = sorted({s.x for s in self.shapes})
        if len(widths) != 1:
            raise ValueError(
                f"The column layout needs images of the same width, got {widths}"
            )
        width = widths[0]
        max_height = max(s.y for s in self.shapes)
        if target_chunk_size < max(max_height, width):
            raise ValueError(
                f"The column layout needs a target chunk size ({target_chunk_size}) "
                f"of at least the tallest image height ({max_height}) and the image "
                f"width ({width})"
            )
        n_cols = target_chunk_size // width

        positions = []
        chunk_i = col = y = 0
        for shape in self.shapes:
            if y + shape.y > target_chunk_size:
                y, col = 0, col + 1
                if col == n_cols:
                    col, chunk_i = 0, chunk_i + 1
            positions.append(_ChunkPosition(chunk_i, y, col * width))
            y += shape.y
        return positions, (target_chunk_size, n_cols * width)

    def _place_chunks(
        self, positions: list[_ChunkPosition], layout: Literal["column", "row"]
    ) -> tuple[tuple[tuple[int, int], ...], MosaicSize]:
        """Place the chunks on a grid that is as square as possible.

        The "column" layout fills the grid column by column, the "row" layout row by
        row, so that only the last column (or row) is partly filled.

        Returns:
            The (y, x) origin of each image in the mosaic, and the mosaic size.
        """
        chunk_y, chunk_x = self.chunk
        n_chunks = positions[-1].chunk + 1
        match layout:
            case "column":
                # Same rule on the transposed grid
                n_cols, n_rows = _square_grid(n_chunks, (chunk_x, chunk_y))
            case "row":
                n_rows, n_cols = _square_grid(n_chunks, self.chunk)

        origins = []
        for position in positions:
            match layout:
                case "column":
                    col, row = divmod(position.chunk, n_rows)
                case "row":
                    row, col = divmod(position.chunk, n_cols)
            origins.append((row * chunk_y + position.y, col * chunk_x + position.x))
        return tuple(origins), MosaicSize(y=n_rows * chunk_y, x=n_cols * chunk_x)


def _square_grid(n_cells: int, cell: tuple[int, int]) -> tuple[int, int]:
    """(n_rows, n_cols) of a row-major grid of (y, x) cells, as square as possible"""
    n_cols = math.ceil(math.sqrt(n_cells * cell[0] / cell[1]))
    return math.ceil(n_cells / n_cols), n_cols


class TiffMetadata(NamedTuple):
    """Image shapes and metadata of a sequence of TIFF files"""

    shapes: tuple[ImageShape, ...]
    channel_labels: tuple[str, ...]
    pixel_size: PixelSize


def read_tiff_metadata(tif_paths: Sequence[Path]) -> TiffMetadata:
    """Read the (y, x) shape of each TIFF file and their common metadata.

    Raises a ValueError if the files have mismatching channels or pixel size.
    """
    if not tif_paths:
        raise ValueError("No TIFF files provided to build the mosaic layout")

    shapes: list[ImageShape] = []
    channel_labels: set[tuple[str, ...]] = set()
    pixel_size: set[PixelSize] = set()
    for tif_path in tif_paths:
        with tifffile.TiffFile(tif_path) as tif:
            page = tif.pages.first
            shapes.append(ImageShape(y=page.imagelength, x=page.imagewidth))
            channel_labels.add(_get_channel_labels(tif=tif))
            pixel_size.add(_get_pixel_size(tif=tif))

    # Check that all images have the same number of channels and pixel size
    if len(channel_labels) != 1:
        raise ValueError("The provided TIFF images have mismatching channels")
    if len(pixel_size) != 1:
        raise ValueError("The provided TIFF images have mismatching pixel size")

    return TiffMetadata(
        shapes=tuple(shapes),
        channel_labels=channel_labels.pop(),
        pixel_size=pixel_size.pop(),
    )


def _get_pixel_size(tif: tifffile.TiffFile) -> PixelSize:
    """Return the (y, x) pixel size in micrometers of a BD S8/A8 TIFF.

    The absolute values of the XResolution/YResolution tags written by the S8/A8
    are off by orders of magnitude, so they are not used directly. Instead, the image
    width is assumed to span the fixed 60 µm beam path of the instrument (104 spots
    across 60 µm, see 10.1126/science.abj3013), and only the ratio of the
    resolution tags is used to derive the y pixel size from the x pixel size.

    NOTE: this is specific to the BD S8/A8 instruments. It is a candidate for a
    per-instrument implementation if more instruments are supported.
    """
    # Width of the beam path imaged across x, in micrometers
    image_width_um = 60.0

    page = tif.pages.first
    # Only the y/x anisotropy of the resolution tags is reliable
    x_res, y_res = page.get_resolution()
    pixel_size_x = image_width_um / page.imagewidth
    pixel_size = PixelSize(y=pixel_size_x * x_res / y_res, x=pixel_size_x)
    return pixel_size


def _get_channel_labels(tif: tifffile.TiffFile) -> tuple[str, ...]:
    """Return the sanitized channel labels from the PageName tag of each tif page.

    Labels are sanitized with `sanitize_string`. Pages without a PageName tag,
    or whose label is empty after sanitizing, fall back to "channel_{i}".
    Raises a ValueError if two labels are identical after sanitizing.

    NOTE: this is specific to the BD S8/A8 instruments. It is a candidate for a
    per-instrument implementation if more instruments are supported.
    """
    labels: list[str] = []
    raw_labels: dict[str, str] = {}
    for i, page in enumerate(tif.pages):
        # aspage() narrows TiffPage | TiffFrame to TiffPage, which holds the tags
        page_name = page.aspage().tags.get("PageName")
        raw_label = str(page_name.value) if page_name is not None else ""
        label = sanitize_string(raw_label) or f"channel_{i}"
        if label in raw_labels:
            raise ValueError(
                f"Channel labels {raw_labels[label]!r} and {raw_label!r} in "
                f"{tif.filename} are both sanitized to {label!r}."
            )
        raw_labels[label] = raw_label
        labels.append(label)
    return tuple(labels)
