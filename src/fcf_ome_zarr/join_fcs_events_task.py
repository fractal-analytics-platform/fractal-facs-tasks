"""Join the FCS events to the region props features of their objects."""

import logging
from typing import NamedTuple

import polars as pl
from ngio import open_ome_zarr_container
from ngio.tables import FeatureTable
from pydantic import validate_call

from fcf_ome_zarr.constants import (
    EVENT_INDEX_KEY,
    FCS_EVENTS_TABLE,
    JOINED_FEATURES_TABLE,
    REGION_PROPS_TABLE,
    TABLE_BACKEND,
)
from fcf_ome_zarr.fcs import FcsEventsTable
from fcf_ome_zarr.fcs.bd import bd_parameters
from fcf_ome_zarr.utils import sanitize_string

logger = logging.getLogger("join_fcs_events_task")

# Prefixes of the columns from the region props and the FCS events
IMAGE_SOURCE = "IMG"
FCS_SOURCE = "FCS"
# Number of objects linked to the same FCS event
N_LABELS_COLUMN = "n_labels"

# BD imaging features with a direct counterpart in the region props features
BD_FEATURE_NAMES = {
    "Total Intensity": "intensity_total",
    "Max Intensity": "intensity_max",
}
# BD pulse measurements
BD_PULSE_NAMES = {
    "A": "pulse_area",
    "H": "pulse_height",
    "W": "pulse_width",
    "T": "pulse_t",
}


def _name(value: str) -> str:
    """Sanitize a feature or channel name, without the "-" separating channels."""
    return sanitize_string(value).replace("-", "_")


class JoinedColumn(NamedTuple):
    """Source, feature and channels of a column of the joined table.

    The column is named "<source>_<feature>-<channel>[-<channel>]".
    """

    source: str
    feature: str
    channels: tuple[str, ...]

    @property
    def name(self) -> str:
        """Column name in the joined table."""
        return "-".join([f"{self.source}_{self.feature}", *self.channels])


def _channel_names(
    channel_labels: list[str], imaging_stains: dict[str, str]
) -> dict[str, str]:
    """Name of each image channel in the joined columns: its stain, if any."""
    names = {c: _name(c) for c in channel_labels}
    return names | {c: _name(stain) for c, stain in imaging_stains.items()}


def _region_props_columns(
    columns: list[str], channel_names: dict[str, str]
) -> dict[str, JoinedColumn]:
    """Joined column of each region props feature, e.g. "intensity_max-FSC"."""
    joined = {}
    for column in columns:
        feature, *channels = column.split("-")
        if not all(c in channel_names for c in channels):
            # Features with one column per eigenvalue, e.g. "inertia_tensor_eigvals-0"
            feature, channels = column.replace("-", "_"), []
        joined[column] = JoinedColumn(
            IMAGE_SOURCE, feature, tuple(channel_names[c] for c in channels)
        )
    return joined


def _fcs_columns(
    fcs_text: dict[str, str], channel_names: dict[str, str]
) -> dict[str, JoinedColumn]:
    """Joined column of each FCS parameter, e.g. "Total Intensity (FITC)"."""
    order = list(channel_names)
    joined = {}
    for name, parameter in bd_parameters(fcs_text).items():
        channels = parameter.channels
        if parameter.type == "imaging_feature":
            feature = BD_FEATURE_NAMES.get(
                parameter.feature, _name(parameter.feature).lower()
            )
            # Pairs in the order of the image channels, as in the region props
            channels = tuple(sorted(channels, key=order.index))
        elif parameter.type in ("pulse", "unmixed"):
            feature = BD_PULSE_NAMES[parameter.feature]
        else:
            feature = _name(parameter.feature)
        joined[name] = JoinedColumn(
            FCS_SOURCE, feature, tuple(channel_names.get(c, _name(c)) for c in channels)
        )
    return joined


@validate_call
def join_fcs_events_task(
    *,
    # Fractal managed parameters
    zarr_url: str,
    # Input parameters
    output_table_name: str = JOINED_FEATURES_TABLE,
    overwrite: bool = True,
    # Input tables
    region_props_table_name: str = REGION_PROPS_TABLE,
    fcs_events_table_name: str = FCS_EVENTS_TABLE,
) -> None:
    """Join the FCS event of each object to its region props features.

    Writes a feature table with one row per object: its region props features,
    prefixed with "IMG_", and the parameters of its FCS event, prefixed with
    "FCS_". Columns are named "<feature>-<channel>", with the stain of the
    stained channels, e.g. "IMG_intensity_total-FITC" and
    "FCS_intensity_total-FITC". The "n_labels" column counts the objects of
    each event, whose FCS parameters are repeated for each of them.

    Args:
        zarr_url (str): URL to the OME-Zarr container
        output_table_name (str): Name for the output feature table.
        overwrite (bool): Whether to overwrite an existing table.
            Defaults to True.
        region_props_table_name (str): Name of the table written by the Region
            Props Features task.
        fcs_events_table_name (str): Name of the table of the FCS events,
            written by the converter.
    """
    logger.info(f"{zarr_url=}")
    ome_zarr = open_ome_zarr_container(zarr_url)
    if not overwrite and output_table_name in ome_zarr.list_tables():
        raise FileExistsError(
            f"Table {output_table_name} already exists. "
            "Set overwrite=True to overwrite it."
        )

    region_props = ome_zarr.get_feature_table(region_props_table_name)
    fcs_events = ome_zarr.get_table_as(fcs_events_table_name, FcsEventsTable)
    channel_names = _channel_names(
        ome_zarr.get_image().channel_labels, fcs_events.meta.recording.imaging_stains
    )

    props_df = region_props.lazy_frame.collect()
    fcs_df = fcs_events.lazy_frame.collect()
    keys = ["label", EVENT_INDEX_KEY]
    columns = _region_props_columns(
        [c for c in props_df.columns if c not in keys], channel_names
    ) | _fcs_columns(fcs_events.meta.fcs_text, channel_names)
    names = [column.name for column in columns.values()]

    missing = set(props_df[EVENT_INDEX_KEY]) - set(fcs_df[EVENT_INDEX_KEY])
    if missing:
        raise ValueError(
            f"Events {sorted(missing)} of {region_props_table_name} are not in "
            f"{fcs_events_table_name}."
        )

    joined = (
        props_df.join(fcs_df, on=EVENT_INDEX_KEY, how="left", validate="m:1")
        .rename({old: column.name for old, column in columns.items()})
        .with_columns(pl.len().over(EVENT_INDEX_KEY).alias(N_LABELS_COLUMN))
        .select(*keys, N_LABELS_COLUMN, *names)
        .sort("label")
    )

    ome_zarr.add_table(
        name=output_table_name,
        table=FeatureTable(
            table_data=joined, reference_label=region_props.reference_label
        ),
        overwrite=overwrite,
        backend=TABLE_BACKEND,
    )
    logger.info(f"Table {output_table_name} written.")


if __name__ == "__main__":
    from fractal_task_tools.task_wrapper import run_fractal_task

    run_fractal_task(task_function=join_fcs_events_task)
