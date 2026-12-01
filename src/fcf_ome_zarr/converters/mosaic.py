"""Mosaic layout shared by the converters."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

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
    """Tile size of the aligned layout, equal to the max (y, x) shape of all images"""

    y: int
    x: int


class MosaicSize(NamedTuple):
    """Size of the mosaic OME-Zarr in pixels"""

    y: int
    x: int


class MosaicLayout:
    """Position of each image in the mosaic, and the chunk and shard shapes.

    The placement follows `parameters.layout`. Every chunk holds only whole images.

    Attributes:
        shapes: (y, x) shape of each image, in image order.
        pixel_size: (y, x) pixel size in micrometers, shared by all images.
        channel_labels: Channel labels, shared by all images.
        origins: (y, x) origin of each image in the mosaic in pixels, in image order.
        size: Total (y, x) size of the mosaic, in pixels.
        chunk: (y, x) chunk shape, in pixels.
        shard: (y, x) shard shape in pixels, or None without sharding.
    """

    def __init__(
        self,
        shapes: Sequence[ImageShape],
        pixel_size: PixelSize,
        channel_labels: tuple[str, ...],
        parameters: MosaicParameters,
    ) -> None:
        """Place the images as set by `parameters.layout`.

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
            case "aligned":
                self.origins, self.size, self.chunk = self._place_aligned(
                    parameters.chunk_side
                )

        n = parameters.chunks_per_shard_side
        self.shard = None if n is None else (n * self.chunk[0], n * self.chunk[1])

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

    def _place_aligned(
        self, chunk_side: int
    ) -> tuple[tuple[tuple[int, int], ...], MosaicSize, tuple[int, int]]:
        """One image per tile of a regular grid, with tiles of the largest image shape.

        Images fill the grid row by row, from the top left corner of each tile. The
        number of columns makes the mosaic as square as possible. Chunks are the whole
        number of tiles closest to `chunk_side` pixels along each axis (at least one).

        Returns:
            The origins of the images, the mosaic size and the chunk shape.
        """
        tile = _TileSize(
            y=max(s.y for s in self.shapes), x=max(s.x for s in self.shapes)
        )
        n_cols = math.ceil(math.sqrt(self.n_images * tile.y / tile.x))
        n_rows = math.ceil(self.n_images / n_cols)
        origins = tuple(
            ((i // n_cols) * tile.y, (i % n_cols) * tile.x)
            for i in range(self.n_images)
        )
        size = MosaicSize(y=n_rows * tile.y, x=n_cols * tile.x)
        chunk = (
            max(1, round(chunk_side / tile.y)) * tile.y,
            max(1, round(chunk_side / tile.x)) * tile.x,
        )
        return origins, size, chunk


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
