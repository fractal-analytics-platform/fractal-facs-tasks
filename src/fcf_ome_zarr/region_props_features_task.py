"""Measure the objects of a label image of a mosaic and save the features as a table."""

import itertools
import logging
import math
from dataclasses import dataclass, field
from typing import Self

import numpy as np
import polars as pl
from ngio import PixelSize, Roi, open_ome_zarr_container
from ngio.iterators import FeatureExtractorIterator
from ngio.tables import FeatureTable
from ngio.transforms import ZoomTransform
from pydantic import validate_call
from skimage import measure

from fcf_ome_zarr.constants import (
    EVENT_INDEX_KEY,
    FOV_ROI_TABLE,
    PROCESSING_ROI_TABLE,
    TABLE_BACKEND,
)

logger = logging.getLogger("region_props_features_task")

INTENSITY_PROPERTIES = (
    "intensity_max",
    "intensity_mean",
    "intensity_median",
    "intensity_min",
    "intensity_std",
)

# Imaging channels of the BD instruments. All other channels are fluorescence
IMAGING_CHANNELS = ("LightLoss_Imaging", "FSC", "SSC_Imaging")


def bd_features(
    image: np.ndarray,
    label: np.ndarray,
    channel_labels: list[str],
    pixel_size: tuple[float, float],
) -> dict[str, list[float]]:
    """Proxies of the image features computed by the BD CellView software.

    All features are computed on the pixels of each object's mask, with
    intensity weights and distances in physical units:
    - "intensity_total-<c>": sum of the pixel intensities.
    - "centroid_weighted_delta-<c>": distance between the intensity-weighted
      centroid and the mask centroid.
    - "radial_moment-<c>": intensity-weighted mean distance of the pixels from
      the intensity-weighted centroid.
    - "delta_com-<c1>-<c2>": distance between the intensity-weighted centroids
      of two channels, for all channel pairs.
    - "correlation-<c1>-<c2>": Pearson correlation of the pixel intensities of
      two fluorescence channels.
    """
    assert set(IMAGING_CHANNELS) <= set(channel_labels), (
        f"Expected the imaging channels {IMAGING_CHANNELS} in {channel_labels}"
    )
    fluo = [i for i, c in enumerate(channel_labels) if c not in IMAGING_CHANNELS]
    channel_pairs = list(itertools.combinations(range(len(channel_labels)), 2))
    fluo_pairs = list(itertools.combinations(fluo, 2))

    features = {}
    for region in measure.regionprops(label):
        pixels = image[region.coords[:, 0], region.coords[:, 1]]
        intensities = pixels.astype(np.float64)  # (N, C)
        coords = region.coords * np.asarray(pixel_size)  # (N, yx)
        total = intensities.sum(axis=0)  # (C,)
        centroids = intensities.T @ coords / total[:, None]  # (C, yx)
        delta = np.linalg.norm(centroids - coords.mean(axis=0), axis=1)
        distances = np.linalg.norm(coords[:, None] - centroids[None], axis=2)
        radial = (intensities * distances).sum(axis=0) / total
        corr = np.corrcoef(intensities.T)
        assert isinstance(corr, np.ndarray)  # (C, C), never a scalar for 2D input

        values = {}
        for i, c in enumerate(channel_labels):
            values[f"intensity_total-{c}"] = total[i]
            values[f"centroid_weighted_delta-{c}"] = delta[i]
            values[f"radial_moment-{c}"] = radial[i]
        for i, j in channel_pairs:
            pair = f"{channel_labels[i]}-{channel_labels[j]}"
            values[f"delta_com-{pair}"] = np.linalg.norm(centroids[i] - centroids[j])
        for i, j in fluo_pairs:
            pair = f"{channel_labels[i]}-{channel_labels[j]}"
            values[f"correlation-{pair}"] = corr[i, j]
        for key, value in values.items():
            features.setdefault(key, []).append(float(value))
    return features


def region_props_features_func(
    image: np.ndarray,
    label: np.ndarray,
    channel_labels: list[str],
    pixel_size: tuple[float, float],
) -> dict:
    """Extract region properties features from a label image.

    Intensity features are computed for every channel of the image and named
    "<property>-<channel label>".
    """
    assert image.ndim in (3, 4), "Image must be 3D yxc or 4D yxzc "
    assert image.shape[-1] == len(channel_labels), (
        "Number of channel labels must match the image channels"
    )
    assert image.ndim == label.ndim, (
        "Image and label must have the same number of dimensions"
    )
    # Since we query the label image as yxc or yxzc, we need to ensure
    # it has a single channel and we need to squeeze the channel dimension
    assert label.shape[-1] == 1, "Label image must have a single channel"
    label = label[..., 0]

    # Perform region props extraction
    props = measure.regionprops_table(
        label,
        intensity_image=image,
        properties=[
            "label",
            "area",
            "area_bbox",
            "area_convex",
            "axis_major_length",
            "axis_minor_length",
            "eccentricity",
            "equivalent_diameter_area",
            "euler_number",
            "extent",
            "feret_diameter_max",
            "inertia_tensor_eigvals",
            "solidity",
            *INTENSITY_PROPERTIES,
        ],
        spacing=pixel_size,
    )
    # regionprops suffixes intensity features with the channel index,
    # replace it with the channel label
    for prop in INTENSITY_PROPERTIES:
        for i, channel_label in enumerate(channel_labels):
            props[f"{prop}-{channel_label}"] = props.pop(f"{prop}-{i}")
    props["axis_ratio"] = props["axis_minor_length"] / props["axis_major_length"]
    props.update(bd_features(image, label, channel_labels, pixel_size))
    return props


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


@dataclass
class _LabelToEvent:
    """Link each label to the FCS event of its FOV, one block at a time.

    Call `add_block` for every block, then read the results:
    - `event_indices`: the event of each label lying within a single FOV
    - `errors`: the other labels, which touch several FOVs or the padding
    """

    # FCS event and pixel bounds (y_start, y_stop, x_start, x_stop) of each FOV
    fovs: pl.DataFrame
    pixel_size: PixelSize
    # Events of the FOVs each label touches, possibly more than one
    label_events: dict[int, set[int]] = field(default_factory=dict)
    # Labels with pixels in the padding between FOVs
    labels_in_padding: set[int] = field(default_factory=set)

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

    def add_block(self, label: np.ndarray, block: Roi) -> np.ndarray:
        """Record the FOVs and padding touched by the labels of one block.

        `label` has yx as its first two axes. Returns the yx mask of the FOV
        pixels of the block.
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

        in_fov = np.zeros(label.shape[:2], dtype=bool)
        for fov in self.fovs.filter(inside).iter_rows(named=True):
            y = slice(fov["y_start"] - b["y_start"], fov["y_stop"] - b["y_start"])
            x = slice(fov["x_start"] - b["x_start"], fov["x_stop"] - b["x_start"])
            in_fov[y, x] = True
            for label_id in np.unique(label[y, x]).tolist():
                if label_id > 0:
                    self.label_events.setdefault(label_id, set()).add(
                        fov[EVENT_INDEX_KEY]
                    )
        outside = label[~in_fov]
        self.labels_in_padding.update(np.unique(outside[outside > 0]).tolist())
        return in_fov

    def _valid(self) -> dict[int, int]:
        """Event of each label lying within a single FOV."""
        return {
            label_id: next(iter(events))
            for label_id, events in self.label_events.items()
            if len(events) == 1 and label_id not in self.labels_in_padding
        }

    def event_indices(self) -> pl.DataFrame:
        """Event of each label lying within a single FOV."""
        valid = self._valid()
        return pl.DataFrame(
            {"label": list(valid), EVENT_INDEX_KEY: list(valid.values())},
            schema={"label": pl.Int64, EVENT_INDEX_KEY: pl.Int64},
        )

    def errors(self) -> pl.DataFrame:
        """Labels touching several FOVs or the padding."""
        labels = sorted(
            (self.label_events.keys() | self.labels_in_padding) - self._valid().keys()
        )
        return pl.DataFrame(
            {
                "label": labels,
                "n_fovs": [len(self.label_events.get(i, ())) for i in labels],
                "outside_fovs": [i in self.labels_in_padding for i in labels],
            },
            schema={"label": pl.Int64, "n_fovs": pl.Int64, "outside_fovs": pl.Boolean},
        )


@validate_call
def region_props_features_task(
    *,
    # Fractal managed parameters
    zarr_url: str,
    # Input parameters
    label_image_name: str,
    output_table_name: str = "region_props_features",
    strict: bool = False,
    overwrite: bool = True,
    # Input tables
    fov_roi_table_name: str = FOV_ROI_TABLE,
    processing_roi_table_name: str = PROCESSING_ROI_TABLE,
) -> None:
    """Measure the objects of a label image and save the features as a table.

    Features include morphology, per-channel intensity and proxies of the BD
    CellView image features, in physical units. Each object is linked to the
    FCS event of its FOV in the "event_index" column.

    Objects that are not within a single FOV are segmentation errors: they are
    left out of the feature table and listed in the
    "<output_table_name>_segmentation_errors" table.

    Args:
        zarr_url (str): URL to the OME-Zarr container
        label_image_name (str): Name of the label image to analyze.
        output_table_name (str): Name for the output feature table.
        strict (bool): Whether to fail on segmentation errors instead of
            logging a warning. Defaults to False.
        overwrite (bool): Whether to overwrite existing tables.
            Defaults to True.
        fov_roi_table_name (str): Name of the ROI table with one ROI per FOV.
        processing_roi_table_name (str): Name of the ROI table with the blocks
            of whole FOVs to process one at a time.
    """
    logger.info(f"{zarr_url=}")

    ome_zarr = open_ome_zarr_container(zarr_url)
    logger.info(f"{ome_zarr=}")

    errors_table_name = f"{output_table_name}_segmentation_errors"
    for table_name in (output_table_name, errors_table_name):
        if not overwrite and table_name in ome_zarr.list_tables():
            # Fail before the measurements, not when writing the table
            raise FileExistsError(
                f"Table {table_name} already exists. "
                "Set overwrite=True to overwrite it."
            )

    image = ome_zarr.get_image()
    logger.info(f"{image=}")
    label_image = ome_zarr.get_label(
        name=label_image_name, pixel_size=image.pixel_size, strict=False
    )
    logger.info(f"{label_image=}")

    # Some regionprops features fail on a z singleton, so 2D images are read as yxc
    axes_order = "yxc" if image.is_2d else "yxzc"
    iterator = FeatureExtractorIterator(
        input_image=image,
        input_label=label_image,
        axes_order=axes_order,
        # Match the label to the image resolution
        label_transforms=[
            ZoomTransform(input_image=label_image, target_image=image, order="nearest")
        ],
    ).by_zyx(strict=False)

    # Process the image one block of the processing ROI table at a time, to keep
    # memory bounded. Blocks hold whole FOVs, so only objects that are not within
    # a single FOV can be split between blocks
    iterator = iterator.product(ome_zarr.get_roi_table(processing_roi_table_name))

    label_to_event = _LabelToEvent.from_rois(
        ome_zarr.get_generic_roi_table(name=fov_roi_table_name).rois(), image.pixel_size
    )
    tables = []
    for input_data, label_data, block in iterator.iter_as_numpy():
        in_fov = label_to_event.add_block(label_data[..., 0], block)
        # Measure only the FOV pixels: the padding holds no data, and objects
        # in it are segmentation errors, dropped below
        in_fov = np.expand_dims(in_fov, tuple(range(2, label_data.ndim)))
        props = region_props_features_func(
            image=input_data,
            label=np.where(in_fov, label_data, 0),
            channel_labels=image.channel_labels,
            pixel_size=(image.pixel_size.y, image.pixel_size.x),
        )
        tables.append(pl.DataFrame(props))

    errors_df = label_to_event.errors()
    if errors_df.height > 0:
        message = (
            f"{errors_df.height} labels of {label_image_name} are not within a "
            "single FOV."
        )
        if strict:
            raise ValueError(message)
        logger.warning(f"{message} They are listed in the table {errors_table_name}.")

    # The inner join drops the errors, including the objects split between
    # blocks, which appear once per block
    feature_df = (
        pl.concat(tables, how="diagonal_relaxed")
        .with_columns(pl.col("label").cast(pl.Int64))
        .join(label_to_event.event_indices(), on="label", how="inner")
    )

    for table_name, df in (
        (output_table_name, feature_df),
        (errors_table_name, errors_df),
    ):
        ome_zarr.add_table(
            name=table_name,
            table=FeatureTable(table_data=df, reference_label=label_image_name),
            overwrite=overwrite,
            backend=TABLE_BACKEND,
        )
    logger.info(f"Tables {output_table_name} and {errors_table_name} written.")
    return None


if __name__ == "__main__":
    from fractal_task_tools.task_wrapper import run_fractal_task

    run_fractal_task(task_function=region_props_features_task)
