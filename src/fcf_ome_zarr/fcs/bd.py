"""Recording metadata of BD FACSChorus FCS files."""

import json
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, field_serializer

from fcf_ome_zarr.utils import sanitize_string

_CREATOR_PREFIX = "BD FACSChorus "
# JSON keyword written by BD FACSChorus, with the full recording configuration
_DATA_RECORD = "bdchorusdatarecord"
_REQUIRED_KEYWORDS = ("cyt", "creator", "begindatetime", _DATA_RECORD)
# Laser name of the imaging channels in the Chorus configuration
_IMAGING_LASER = "Imaging"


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
