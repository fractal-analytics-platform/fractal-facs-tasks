from pathlib import Path

import numpy as np
import pytest
from ngio import open_ome_zarr_container

from fcf_ome_zarr.converters.utils import AdvancedBDConverterParameters
from fcf_ome_zarr.fcs import FcsEventsTable
from fcf_ome_zarr.join_fcs_events_task import join_fcs_events_task
from fcf_ome_zarr.region_props_features_task import region_props_features_task
from tests.example_data import BD_S8_FCS_PATH, EXAMPLE_MOSAIC, convert_bd_s8

TABLE_NAME = "joined_features"


@pytest.fixture
def zarr_url(tmp_path: Path) -> str:
    """S8 example with region props of 3 objects: 5 in event 0, 2 and 7 in event 3."""
    zarr_url = convert_bd_s8(
        tmp_path,
        fcs_file_path=BD_S8_FCS_PATH,
        advanced_parameters=AdvancedBDConverterParameters(mosaic=EXAMPLE_MOSAIC),
    )
    label_img = np.zeros((146, 208), dtype=np.uint32)
    label_img[10:20, 10:20] = 5
    label_img[100:110, 150:160] = 2
    label_img[120:125, 120:125] = 7
    label = open_ome_zarr_container(zarr_url).derive_label(name="cells")
    label.set_array(label_img)
    label.consolidate()
    region_props_features_task(zarr_url=zarr_url, label_image_name="cells")
    return zarr_url


def test_join(zarr_url: str):
    join_fcs_events_task(zarr_url=zarr_url)

    ome_zarr = open_ome_zarr_container(zarr_url)
    table = ome_zarr.get_feature_table(TABLE_NAME)
    df = table.dataframe
    assert table.reference_label == "cells"
    assert df["n_labels"].to_dict() == {2: 2, 5: 1, 7: 2}

    # Image and FCS features named alike, by stain (SYBR24*) or channel label
    props = ome_zarr.get_feature_table("region_props_features").dataframe
    fcs = ome_zarr.get_feature_table("fcs_events").dataframe
    stained = "Imaging_BP_534_46_LP_505"
    assert (
        df.loc[5, "IMG_intensity_total-SYBR24"]
        == props.loc[5, f"intensity_total-{stained}"]
    )
    assert (
        df.loc[7, "FCS_intensity_total-SYBR24"]
        == fcs.loc[3, "Total Intensity (SYBR24*)"]
    )
    # BD pairs in the order of the image channels, as in the region props
    pair = "delta_com-LightLoss_Imaging-SSC_Imaging"
    assert (
        df.loc[2, f"FCS_{pair}"]
        == fcs.loc[3, "Delta CoM (SSC (Imaging)/LightLoss (Imaging))"]
    )
    assert f"IMG_{pair}" in df.columns
    # Other FCS parameters and region props features
    assert df.loc[5, "FCS_pulse_area-B2_515"] == fcs.loc[0, "B2 (515)-A"]
    assert df.loc[5, "FCS_time"] == fcs.loc[0, "Time"]
    assert "IMG_inertia_tensor_eigvals_0" in df.columns


def test_tidy(zarr_url: str):
    join_fcs_events_task(zarr_url=zarr_url)

    ome_zarr = open_ome_zarr_container(zarr_url)
    wide = ome_zarr.get_feature_table(TABLE_NAME).dataframe
    tidy = ome_zarr.get_table(f"{TABLE_NAME}_tidy").lazy_frame.collect()
    # One row per object and feature
    assert tidy.height == wide.shape[0] * (wide.shape[1] - 2)
    pair = tidy.filter(
        label=2,
        source="FCS",
        feature="delta_com",
        channel_1="LightLoss_Imaging",
        channel_2="SSC_Imaging",
    )
    assert (
        pair["value"].item()
        == wide.loc[2, "FCS_delta_com-LightLoss_Imaging-SSC_Imaging"]
    )
    eigval = tidy.filter(label=5, feature="inertia_tensor_eigvals_0")
    assert eigval["source"].item() == "IMG"
    assert eigval["channel_1"].item() is None


def test_missing_events_raise(zarr_url: str):
    # FCS events without event 3
    ome_zarr = open_ome_zarr_container(zarr_url)
    fcs = ome_zarr.get_table_as("fcs_events", FcsEventsTable)
    events = fcs.lazy_frame.collect().filter(event_index=0)
    ome_zarr.add_table(
        "fcs_events", FcsEventsTable(events, meta=fcs.meta), overwrite=True
    )
    with pytest.raises(ValueError, match=r"Events \[3\] of region_props_features"):
        join_fcs_events_task(zarr_url=zarr_url)


def test_no_overwrite(zarr_url: str):
    join_fcs_events_task(zarr_url=zarr_url)
    with pytest.raises(FileExistsError):
        join_fcs_events_task(zarr_url=zarr_url, overwrite=False)
