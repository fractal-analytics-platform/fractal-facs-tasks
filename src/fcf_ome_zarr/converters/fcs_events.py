"""Events of an FCS file and their TEXT keywords, stored as a feature table."""

from pathlib import Path
from typing import Self

import flowio
import numpy as np
import polars as pl
from ngio.tables.backends import TableBackend, TabularData
from ngio.tables.v1 import FeatureTableMeta, FeatureTableV1
from ngio.utils import NgioValueError, ZarrGroupHandler
from pydantic import Field

from fcf_ome_zarr.constants import EVENT_INDEX_KEY


class FcsEventsMeta(FeatureTableMeta):
    """Feature table metadata, plus the TEXT keywords of the FCS file.

    Attributes:
        fcs_text: All TEXT keywords as read by flowio (lowercase, without the
            leading `$`), with their values as unchanged strings.
    """

    fcs_text: dict[str, str] = Field(default_factory=dict)


class FcsEventsTable(FeatureTableV1):
    """All events of an FCS file, as a feature table indexed by `event_index`.

    The FCS keywords are in `meta.fcs_text`. Read the table with
    `ome_zarr.get_table_as(FCS_EVENTS_TABLE, FcsEventsTable)` to access them;
    other readers see a plain feature table.
    """

    def __init__(
        self, table_data: TabularData | None = None, *, meta: FcsEventsMeta
    ) -> None:
        """Initialize the table from its data and metadata."""
        super().__init__(table_data, meta=meta)

    @classmethod
    def from_fcs(cls, fcs_path: Path) -> Self:
        """Read all events and TEXT keywords of an FCS file.

        Columns are the raw ($PnN) parameter names, unchanged. Values are read
        as float32, even for parameters stored as integers. The `event_index` is
        the position of the event in the file.
        """
        fcs = flowio.FlowData(fcs_path)
        events = fcs.as_array(preprocess=False).astype(np.float32)
        data = pl.DataFrame(events, schema=fcs.pnn_labels, orient="row")
        data = data.with_columns(pl.Series(EVENT_INDEX_KEY, np.arange(len(data))))
        meta = FcsEventsMeta(index_key=EVENT_INDEX_KEY, fcs_text=fcs.text)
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
        if not isinstance(self._meta, FcsEventsMeta):
            raise NgioValueError("The table metadata is not of type FcsEventsMeta.")
        return self._meta
