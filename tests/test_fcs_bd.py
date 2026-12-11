import flowio
import pytest

from fcf_ome_zarr.fcs.bd import BdParameter, bd_parameters
from tests.example_data import BD_CHANNEL_LABELS, EXAMPLE_BD_DATASETS


def test_bd_parameters():
    fcs = flowio.FlowData(EXAMPLE_BD_DATASETS["BD_A8"].fcs_path, only_text=True)
    parameters = bd_parameters(fcs.text)

    assert list(parameters) == fcs.pnn_labels
    assert parameters["Delta CoM (FSC/pHrodo red*)"] == BdParameter(
        "imaging_feature", "Delta CoM", ("FSC", "Imaging_BP_598_60_LP_570")
    )
    assert parameters["SSC (Imaging)-A"] == BdParameter("pulse", "A", ("SSC_Imaging",))
    assert parameters["B2 (515)-A"] == BdParameter("pulse", "A", ("B2_515",))
    assert parameters["pHrodo red*-A"] == BdParameter("unmixed", "A", ("pHrodo_red",))
    assert parameters["Time"] == BdParameter("event", "Time", ())
    # Imaging features are on the channels of the images
    channels = {
        c
        for p in parameters.values()
        if p.type == "imaging_feature"
        for c in p.channels
    }
    assert channels == set(BD_CHANNEL_LABELS)


def test_unknown_bd_parameter_raises():
    fcs = flowio.FlowData(EXAMPLE_BD_DATASETS["BD_A8"].fcs_path, only_text=True)
    # Named like a detector, but not one of the recording
    fcs.text[f"p{fcs.text['par']}n"] = "X1 (500)-A"
    with pytest.raises(ValueError, match="Unknown BD parameter"):
        bd_parameters(fcs.text)
