"""Invert one channel of the mosaic image and add it as a new channel."""

import logging
import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated, Any, Literal, override

import numpy as np
from ngio import open_ome_zarr_container
from ngio.tables import GenericTable
from numpy.typing import NDArray
from pydantic import BaseModel, Field, validate_call

from fcf_ome_zarr.constants import (
    FOV_HISTOGRAM_TABLE,
    FOV_ROI_TABLE,
    PROCESSING_ROI_TABLE,
    TABLE_BACKEND,
    UINT16_MAX_INTENSITY,
)
from fcf_ome_zarr.histogram import FovHistogram
from fcf_ome_zarr.utils import FovBounds

logger = logging.getLogger("invert_channel_task")


def invert(img: NDArray[Any], background: float) -> NDArray[Any]:
    """Invert an image around its background: max(0, background - x).

    The result has the dtype of the input; integers are rounded.
    """
    inverted = np.clip(background - img.astype(np.float64), 0, None)
    if np.issubdtype(img.dtype, np.integer):
        inverted = np.round(inverted)
    return inverted.astype(img.dtype)


class _Background(BaseModel, ABC):
    """Base of the background modes."""

    @abstractmethod
    def compute(self, histogram: FovHistogram, channel_label: str) -> float:
        """Background of the channel, from its histogram."""


class MedianBackground(_Background):
    """Background is the median of the channel."""

    mode: Literal["median"] = "median"

    @override
    def compute(self, histogram: FovHistogram, channel_label: str) -> float:
        return histogram.percentile(channel_label, 50)


class MeanBackground(_Background):
    """Background is the mean of the channel."""

    mode: Literal["mean"] = "mean"

    @override
    def compute(self, histogram: FovHistogram, channel_label: str) -> float:
        return histogram.mean(channel_label)


class PercentileBackground(_Background):
    """Background is a percentile of the channel."""

    mode: Literal["percentile"] = "percentile"
    value: Annotated[float, Field(ge=0, le=100)]
    """Percentile of the channel, between 0 and 100."""

    @override
    def compute(self, histogram: FovHistogram, channel_label: str) -> float:
        return histogram.percentile(channel_label, self.value)


class CustomBackground(_Background):
    """Background is a fixed value."""

    mode: Literal["custom"] = "custom"
    value: float
    """
    Background in the units of the image: an integer between 0 and 65535 for
    uint16 images, a value between -8 and 8 for float32 images.
    """

    @override
    def compute(self, histogram: FovHistogram, channel_label: str) -> float:
        # The fixed value, checked against the image dtype
        if histogram.dtype == np.uint16:
            low, high = 0, np.iinfo(np.uint16).max
            if not self.value.is_integer():
                raise ValueError(
                    f"Custom background {self.value} must be an integer for uint16 "
                    "images."
                )
        else:
            low, high = -UINT16_MAX_INTENSITY, UINT16_MAX_INTENSITY
        if not low <= self.value <= high:
            raise ValueError(
                f"Custom background {self.value} is outside [{low}, {high}] for "
                f"{histogram.dtype} images."
            )
        return self.value


BackgroundMode = Annotated[
    MedianBackground | MeanBackground | PercentileBackground | CustomBackground,
    Field(discriminator="mode"),
]
"""How the background of the channel is set."""


@validate_call
def invert_channel_task(
    *,
    # Fractal managed parameters
    zarr_url: str,
    # Input parameters
    channel_label: str,
    background_mode: BackgroundMode = Field(  # noqa: B008
        default_factory=MedianBackground
    ),
    # Input tables
    fov_roi_table_name: str = FOV_ROI_TABLE,
    fov_histogram_table_name: str = FOV_HISTOGRAM_TABLE,
    processing_roi_table_name: str = PROCESSING_ROI_TABLE,
) -> None:
    """Invert one channel and add it to the image as "<channel_label>_inv".

    The channel is inverted around its background c as max(0, c - x), so that
    objects darker than the background become bright. c is computed over the
    FOVs from the FOV histogram table, or set directly, in the units of the
    image. It is logged. The inverted channel is written only inside the FOVs,
    so the padding between FOVs stays 0. The image is processed one block of
    the processing ROI table at a time. The new channel is added to the
    FOV histogram table, and its window is set from it.

    The image is rewritten with the extra channel next to the input, then
    swapped in place of it. Labels, tables and the FCS metadata are kept.

    Args:
        zarr_url (str): URL to the OME-Zarr container
        channel_label (str): Label of the channel to invert.
        background_mode: How the background c is set: the `"median"` (default),
            the `"mean"` or a `"percentile"` of the channel, or a `"custom"` value.
        fov_roi_table_name (str): Name of the ROI table with one ROI per FOV.
        fov_histogram_table_name (str): Name of the table with the per-channel
            histogram of the FOV pixels. The new channel is added to it.
        processing_roi_table_name (str): Name of the ROI table with the blocks
            of whole FOVs to process one at a time.
    """
    logger.info(f"{zarr_url=}, {channel_label=}")

    ome_zarr = open_ome_zarr_container(zarr_url)
    image = ome_zarr.get_image()
    channel_labels = image.channel_labels
    inv_label = f"{channel_label}_inv"
    if channel_label not in channel_labels:
        raise ValueError(f"Channel {channel_label!r} not found in {channel_labels}.")
    if inv_label in channel_labels:
        raise ValueError(f"Channel {inv_label!r} already exists in {zarr_url}.")

    # Unsigned integer (uint16) or float (float32), as written by the converter
    if np.dtype(image.dtype).kind not in "uf":
        raise TypeError(f"Cannot invert images of dtype {image.dtype}.")

    # Background c, leaving out the padding between FOVs
    histogram = FovHistogram.from_table(
        ome_zarr.get_table_as(fov_histogram_table_name, GenericTable)
    )
    background = background_mode.compute(histogram, channel_label)
    logger.info(f"Background of {channel_label}: c = {background}")
    histogram.add_channel(inv_label)

    derived_url = f"{zarr_url}_inverted"
    if Path(derived_url).exists():
        raise FileExistsError(
            f"{derived_url} already exists, likely from a failed run. Delete it "
            "and run the task again."
        )

    # Same chunks and shards as the input, which hold a single channel
    derived = ome_zarr.derive_image(
        store=derived_url,
        channels_policy=len(channel_labels) + 1,
        channels_meta=[*image.channels_meta.channels, inv_label],
        chunks=image.chunks,
        shards=image.zarr_array.shards,
        copy_labels=True,
        copy_tables=True,
    )
    derived_image = derived.get_image()
    logger.info(f"Derived image: {derived_image=}")

    fovs = FovBounds.from_rois(
        ome_zarr.get_roi_table(fov_roi_table_name).rois(), image.pixel_size
    )
    # Channels first, to pick the input channel out of the block; y and x stay last
    axes_order = ["c", *(a for a in image.axes if a != "c")]
    c = channel_labels.index(channel_label)
    for block in ome_zarr.get_roi_table(processing_roi_table_name).rois():
        data = image.get_roi_as_numpy(block, axes_order=axes_order)
        derived_image.set_roi(
            block, data, channel_selection=channel_labels, axes_order=axes_order
        )
        # Invert only inside the FOVs, so the padding stays at 0
        _, in_fov = fovs.in_block(block)
        inverted = np.where(in_fov, invert(data[c : c + 1], background), 0)
        derived_image.set_roi(
            block, inverted, channel_selection=inv_label, axes_order=axes_order
        )
        histogram.add(inv_label, inverted[..., in_fov])
    derived_image.consolidate(mode="auto")

    derived.add_table(
        fov_histogram_table_name,
        histogram.to_table(),
        overwrite=True,
        backend=TABLE_BACKEND,
    )
    derived.set_channel_windows(starts_ends=histogram.viewer_windows())

    # Swap the derived image in place of the input
    tmp_url = f"{zarr_url}_tmp"
    os.rename(zarr_url, tmp_url)
    os.rename(derived_url, zarr_url)
    shutil.rmtree(tmp_url)
    logger.info(f"Channel {inv_label} added to {zarr_url}")

    return None


if __name__ == "__main__":
    from fractal_task_tools.task_wrapper import run_fractal_task

    run_fractal_task(task_function=invert_channel_task)
