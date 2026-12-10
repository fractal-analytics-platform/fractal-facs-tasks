"""Shared helpers: string utils and FOV pixel bounds."""

import math
import re
from dataclasses import dataclass
from typing import Self

import numpy as np
import polars as pl
from ngio import PixelSize, Roi

from fcf_ome_zarr.constants import EVENT_INDEX_KEY


def sanitize_string(value: str) -> str:
    """Turn a string into a name that is safe to use in OME-Zarrs and as a parameter.

    Used e.g. for OME-Zarr names and channel labels. Only letters, digits,
    underscores and dashes are kept. Every run of other characters is replaced
    by a single underscore, and underscores at both ends are removed.
    See https://github.com/fractal-analytics-platform/fractal-tasks-core/issues/843
    """
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")


def _pixel_bounds(roi: Roi, pixel_size: PixelSize) -> dict[str, int]:
    """Whole-pixel yx bounds of a ROI, e.g. {"y_start": 0, "y_stop": 73, ...}.

    Rounded outwards, as ngio does when reading a ROI.
    """
    roi_px = roi.to_slicing_dict(pixel_size)
    bounds = {}
    for a in "yx":
        bounds[f"{a}_start"] = math.floor(roi_px[a].start)
        bounds[f"{a}_stop"] = math.ceil(roi_px[a].stop)
    return bounds


@dataclass(frozen=True)
class FovBounds:
    """Pixel bounds of the FOVs, to find the FOVs of each processing block."""

    # FCS event and pixel bounds (y_start, y_stop, x_start, x_stop) of each FOV
    fovs: pl.DataFrame
    pixel_size: PixelSize

    @classmethod
    def from_rois(cls, fov_rois: list[Roi], pixel_size: PixelSize) -> Self:
        """Collect the FCS event and pixel bounds of each FOV."""
        fovs = pl.DataFrame(
            [
                # FOV names are the FCS event index
                {EVENT_INDEX_KEY: int(roi.get_name()), **_pixel_bounds(roi, pixel_size)}
                for roi in fov_rois
            ]
        )
        return cls(fovs=fovs, pixel_size=pixel_size)

    def in_block(self, block: Roi) -> tuple[pl.DataFrame, np.ndarray]:
        """FOVs within a block and the yx mask of their pixels.

        The FOV bounds are relative to the block. Raises a ValueError if a FOV
        is only partly within the block.
        """
        b = _pixel_bounds(block, self.pixel_size)
        overlaps = (
            (pl.col("y_start") < b["y_stop"])
            & (pl.col("y_stop") > b["y_start"])
            & (pl.col("x_start") < b["x_stop"])
            & (pl.col("x_stop") > b["x_start"])
        )
        inside = (
            (pl.col("y_start") >= b["y_start"])
            & (pl.col("y_stop") <= b["y_stop"])
            & (pl.col("x_start") >= b["x_start"])
            & (pl.col("x_stop") <= b["x_stop"])
        )
        partial = self.fovs.filter(overlaps & ~inside)[EVENT_INDEX_KEY].to_list()
        if partial:
            raise ValueError(
                f"FOVs {partial} are not entirely within a block of the "
                "processing ROI table."
            )

        fovs = self.fovs.filter(inside).with_columns(
            pl.col("y_start", "y_stop") - b["y_start"],
            pl.col("x_start", "x_stop") - b["x_start"],
        )
        mask = np.zeros(
            (b["y_stop"] - b["y_start"], b["x_stop"] - b["x_start"]), dtype=bool
        )
        for fov in fovs.iter_rows(named=True):
            mask[fov["y_start"] : fov["y_stop"], fov["x_start"] : fov["x_stop"]] = True
        return fovs, mask
