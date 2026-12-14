"""Recording metadata of BD FACSChorus FCS files."""

import json
from datetime import datetime
from typing import Literal, NamedTuple, Self

import numpy as np
import polars as pl
from pydantic import BaseModel, field_serializer

from fcf_ome_zarr.utils import sanitize_string

_CREATOR_PREFIX = "BD FACSChorus "
# JSON keyword written by BD FACSChorus, with the full recording configuration
_DATA_RECORD = "bdchorusdatarecord"
_REQUIRED_KEYWORDS = ("cyt", "creator", "begindatetime", _DATA_RECORD)
# Laser name of the imaging channels in the Chorus configuration
_IMAGING_LASER = "Imaging"
# Separator of the laser, filter and name in the ids of the Chorus configuration,
# e.g. "Imaging_|_BP/534/46/LP/505_|_FITC"
_ID_SEPARATOR = "_|_"
# Keyword listing the spectrally unmixed parameters, e.g. "FITC-A,PE-A"
_UNMIXED_KEYWORD = "bdspectral unmixed"
# Integer parameter, 1 for events with a recorded waveform, 0 otherwise
_WAVEFORM_PRESENT = "WaveformPresent"


class BdRecordingMeta(BaseModel):
    """Main metadata of a BD FACSChorus recording.

    Attributes:
        vendor: Always "BD", to tell it apart from other instruments.
        instrument: Instrument model, e.g. "FACSDiscover S8".
        chorus_version: Version of BD FACSChorus that wrote the file.
        schema_version: Version of the Chorus recording configuration schema.
        start_time: Start of the recording (UTC).
        plate_id: Plate of the recording, if recorded from a plate.
        well_id: Well of the recording, if recorded from a plate.
        imaging_stains: Fluorochrome of each stained imaging channel, by
            OME-Zarr channel label (e.g. `{"Imaging_BP_534_46_LP_505": "FITC"}`).
    """

    vendor: Literal["BD"] = "BD"
    instrument: str
    chorus_version: str
    schema_version: str
    start_time: datetime
    plate_id: str | None = None
    well_id: str | None = None
    imaging_stains: dict[str, str]

    @field_serializer("start_time")
    def _serialize_start_time(self, start_time: datetime) -> str:
        return start_time.isoformat()

    @classmethod
    def from_fcs_text(cls, fcs_text: dict[str, str]) -> Self:
        """Read the metadata from the TEXT keywords of a BD FACSChorus FCS file."""
        missing = [key for key in _REQUIRED_KEYWORDS if key not in fcs_text]
        creator = fcs_text.get("creator", "")
        if missing or not creator.startswith(_CREATOR_PREFIX):
            raise ValueError(
                f"Not a BD FACSChorus FCS file (creator {creator!r}, missing "
                f"keywords {missing})."
            )
        config = json.loads(fcs_text[_DATA_RECORD])["RecordingConfiguration"]
        stains = {
            sanitize_string(f"{_IMAGING_LASER}_{fluor['FilterMirrorId']}"): fluor[
                "FluorochromeName"
            ]
            for fluor in config["MappedFluorochromes"]
            if fluor["Laser"] == _IMAGING_LASER
        }
        return cls(
            instrument=fcs_text["cyt"],
            chorus_version=creator.removeprefix(_CREATOR_PREFIX),
            schema_version=config["SchemaVersion"],
            start_time=datetime.fromisoformat(fcs_text["begindatetime"]),
            plate_id=fcs_text.get("plateid"),
            well_id=fcs_text.get("wellid"),
            imaging_stains=stains,
        )


class BdParameter(NamedTuple):
    """What an FCS parameter (event column) of a BD recording measures.

    Attributes:
        type: "imaging_feature" (computed from the images), "pulse" (pulse of a
            detector), "unmixed" (pulse of a spectrally unmixed stain) or "event"
            (property of the whole event, e.g. "Time").
        feature: As named by BD, e.g. "Total Intensity", "A" (pulse area), "Time".
        channels: Channels the feature is measured on, sanitized like the OME-Zarr
            channel labels, in BD's order. Empty for events.
    """

    type: Literal["imaging_feature", "pulse", "unmixed", "event"]
    feature: str
    channels: tuple[str, ...]


def bd_parameters(fcs_text: dict[str, str]) -> dict[str, BdParameter]:
    """What each parameter of a BD FACSChorus FCS file measures, by parameter name.

    Read from the TEXT keywords, e.g.:
    - "Delta CoM (FSC/FITC)": the imaging feature "Delta CoM" on the channels
      ("FSC", "Imaging_BP_534_46_LP_505")
    - "B2 (515)-A": the pulse "A" of the detector "B2_515"
    - "FITC-A": the pulse "A" of the unmixed stain "FITC"
    - "Time": an event property
    """
    config = json.loads(fcs_text[_DATA_RECORD])["RecordingConfiguration"]
    records = config["ParameterRecords"]
    # Scatter detectors are named by their signal, e.g. "SSC (Imaging)", the
    # others by the detector, e.g. "B2 (515)"
    scatter = {
        r["LaserFilterMirrorId"]: r["FluorName"]
        for r in records
        if r["DetectorKind"] == "SCATTER"
    }
    detectors = {
        r["FluorName"] if r["DetectorKind"] == "SCATTER" else r["DetectorName"]
        for r in records
    }
    features = {p["Id"]: p for p in config["DynamicParameters"]}
    unmixed = fcs_text.get(_UNMIXED_KEYWORD, "").split(",")

    def image_channel(measurement_id: str) -> str:
        # e.g. "Imaging_|_BP/534/46/LP/505_|_FITC", the name varies with versions
        window = measurement_id.rpartition(_ID_SEPARATOR)[0]
        if window in scatter:
            return sanitize_string(scatter[window])
        return sanitize_string(window.replace(_ID_SEPARATOR, "_"))

    parameters = {}
    for i in range(1, int(fcs_text["par"]) + 1):
        name = fcs_text[f"p{i}n"]
        base, _, suffix = name.rpartition("-")
        if name in features:
            channels = features[name]["MeasurementIds"]
            parameters[name] = BdParameter(
                "imaging_feature",
                features[name]["Kind"],
                tuple(image_channel(m) for m in channels),
            )
        elif name in unmixed:
            parameters[name] = BdParameter("unmixed", suffix, (sanitize_string(base),))
        elif base in detectors:
            parameters[name] = BdParameter("pulse", suffix, (sanitize_string(base),))
        elif "(" in name:
            # Features and detectors are named with parentheses, events are not
            raise ValueError(f"Unknown BD parameter {name!r} in the FCS file.")
        else:
            parameters[name] = BdParameter("event", name, ())
    return parameters


def bd_waveform_present(events: pl.LazyFrame) -> np.ndarray:
    """Whether each event has a recorded waveform, in event order.

    Events without a waveform have no image.
    """
    return (
        events.select(pl.col(_WAVEFORM_PRESENT) == 1).collect().to_series().to_numpy()
    )
