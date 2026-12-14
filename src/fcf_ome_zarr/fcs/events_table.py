"""Events of an FCS file and their metadata, stored as a feature table."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Self, cast

import flowio
import numpy as np
import polars as pl
from ngio.tables.backends import TableBackend, TabularData
from ngio.tables.v1 import FeatureTableMeta, FeatureTableV1
from ngio.utils import ZarrGroupHandler
from pydantic import Field

from fcf_ome_zarr.constants import EVENT_INDEX_KEY
from fcf_ome_zarr.fcs.bd import BdRecordingMeta

# Instrument-specific recording metadata, told apart by `vendor`. Supporting a
# new instrument means adding its model here, as a union.
RecordingMeta = Annotated[BdRecordingMeta, Field(discriminator="vendor")]


class FcsEventsMeta(FeatureTableMeta):
    """Feature table metadata, plus the metadata of the FCS file.

    Attributes:
        recording: Main metadata of the recording, specific to the instrument.
        fcs_text: All TEXT keywords as read by flowio (lowercase, without the
            leading `$`), with their values as unchanged strings.
    """

    recording: RecordingMeta
    fcs_text: dict[str, str]


class FcsEventsTable(FeatureTableV1):
    """All events of an FCS file, as a feature table indexed by `event_index`.

    The FCS metadata is in `meta.recording` and `meta.fcs_text`. Read the
    table with `ome_zarr.get_table_as(FCS_EVENTS_TABLE, FcsEventsTable)` to
    access it; other readers see a plain feature table.
    """

    def __init__(
        self, table_data: TabularData | None = None, *, meta: FcsEventsMeta
    ) -> None:
        """Initialize the table from its data and metadata."""
        super().__init__(table_data, meta=meta)

    @classmethod
    def from_fcs(
        cls,
        fcs_path: Path,
        read_recording: Callable[[dict[str, str]], RecordingMeta],
    ) -> Self:
        """Read all events and the metadata of an FCS file.

        `read_recording` builds the recording metadata of the instrument from the
        TEXT keywords, e.g. `BdRecordingMeta.from_fcs_text`.

        Columns are the raw ($PnN) parameter names, unchanged. Values are raw,
        as float32, or as uint32 for integer parameters. The `event_index` is the
        position of the event in the file.
        """
        fcs = flowio.FlowData(fcs_path)
        # Raw float32 values, without the float64 conversion of `as_array`
        events = np.frombuffer(fcs.events, dtype=np.float32).reshape(
            -1, fcs.channel_count
        )
        data = pl.DataFrame(events, schema=fcs.pnn_labels, orient="row")
        # flowio reads all values as float32: the integer parameters (FCS 3.2
        # `$PnDATATYPE` "I") are read back as uint32, from the same bits
        data = data.with_columns(
            pl.Series(name, events[:, n].view(np.uint32))
            for n, name in enumerate(fcs.pnn_labels)
            if fcs.text.get(f"p{n + 1}datatype") == "I"
        )
        data = data.with_columns(pl.Series(EVENT_INDEX_KEY, np.arange(len(data))))
        meta = FcsEventsMeta(
            index_key=EVENT_INDEX_KEY,
            recording=read_recording(fcs.text),
            fcs_text=fcs.text,
        )
        return cls(data, meta=meta)

    @classmethod
    def from_handler(
        cls,
        handler: ZarrGroupHandler,
        backend: TableBackend | None = None,
        attrs: dict | None = None,
    ) -> Self:
        """Open the table from its Zarr group, with the FCS keywords."""
        return cls._from_handler(
            handler=handler, backend=backend, meta_model=FcsEventsMeta, attrs=attrs
        )

    @property
    def meta(self) -> FcsEventsMeta:
        """Return the metadata of the table."""
        return cast("FcsEventsMeta", self._meta)
