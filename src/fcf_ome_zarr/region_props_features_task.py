"""Measure the objects of a label image of a mosaic and save the features as a table."""

import itertools
import logging

import numpy as np
import pandas as pd
from ngio import Roi, open_ome_zarr_container
from ngio.iterators import FeatureExtractorIterator
from ngio.tables import FeatureTable
from ngio.transforms import ZoomTransform
from pydantic import validate_call
from skimage import measure

from fcf_ome_zarr.constants import PROCESSING_ROI_TABLE, TABLE_BACKEND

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
    roi: Roi,
    channel_labels: list[str],
    pixel_size: tuple[float, float],
) -> dict:
    """Extract region properties features from a label image within a ROI.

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
    # Add some more metadata columns
    # for example, the ROI name and timepoint
    num_regions = len(props["label"])
    props["region"] = [roi.get_name()] * num_regions

    t_slice = roi.get("t")
    if t_slice is not None and t_slice.start is not None:
        props["time"] = [t_slice.start] * num_regions
    return props


@validate_call
def region_props_features_task(
    *,
    # Fractal managed parameters
    zarr_url: str,
    # Input parameters
    label_image_name: str,
    output_table_name: str = "region_props_features",
    overwrite: bool = True,
) -> None:
    """Measure the objects of a label image and save the features as a table.

    Features include morphology, per-channel intensity and proxies of the BD
    CellView image features, in physical units.

    Args:
        zarr_url (str): URL to the OME-Zarr container
        label_image_name (str): Name of the label image to analyze.
        output_table_name (str): Name for the output feature table.
        overwrite (bool): Whether to overwrite an existing feature table.
            Defaults to True.
    """
    logger.info(f"{zarr_url=}")

    ome_zarr = open_ome_zarr_container(zarr_url)
    logger.info(f"{ome_zarr=}")

    if not overwrite and output_table_name in ome_zarr.list_tables():
        # Fail before the measurements, not when writing the table
        raise FileExistsError(
            f"Table {output_table_name} already exists. "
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
    # memory bounded. Blocks hold whole FOVs and each label lies within a single
    # FOV, so no object is split between two blocks
    iterator = iterator.product(ome_zarr.get_roi_table(PROCESSING_ROI_TABLE))

    tables = []
    for input_data, label_data, roi in iterator.iter_as_numpy():
        props = region_props_features_func(
            image=input_data,
            label=label_data,
            roi=roi,
            channel_labels=image.channel_labels,
            pixel_size=(image.pixel_size.y, image.pixel_size.x),
        )
        tables.append(pd.DataFrame(props))
    feature_df = pd.concat(tables).set_index("label")

    ome_zarr.add_table(
        name=output_table_name,
        table=FeatureTable(table_data=feature_df, reference_label=label_image_name),
        overwrite=overwrite,
        backend=TABLE_BACKEND,
    )
    logger.info(f"Feature table {output_table_name} added to OME-Zarr container.")
    return None


if __name__ == "__main__":
    from fractal_task_tools.task_wrapper import run_fractal_task

    run_fractal_task(task_function=region_props_features_task)
