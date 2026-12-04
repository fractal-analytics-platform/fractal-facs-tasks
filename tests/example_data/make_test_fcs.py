"""Write a small test FCS file from a full BD S8 or A8 FCS export.

The full exports (~17 MB, 10000 events x 418 parameters) are too big to commit.
This keeps only the first events, matching the example TIFFs, and a few
parameters. The raw values are written as float32, so they are bit-identical to
the source.
Of the TEXT metadata, only the BD keywords read by the converter are kept, and the
"bdchorusdatarecord" JSON is reduced to the fields it reads. flowio writes the
other standard keywords.

Usage:
    python make_test_fcs.py <full_fcs_path> <output_fcs_path>
"""

import json
import sys
from pathlib import Path

import flowio
import numpy as np

N_EVENTS = 4
COLUMNS = [
    "FSC-A",
    "FSC-H",
    "SSC (Imaging)-A",
    "LightLoss (Imaging)-A",
    "Size (FSC)",
    "Total Intensity (FSC)",
    "Time",
    "SpectralEventWidth",
]
# Kept when present: plate and well are only written for plate recordings
KEYWORDS = ["cyt", "creator", "begindatetime", "plateid", "wellid"]
DATA_RECORD = "bdchorusdatarecord"
DATA_RECORD_FIELDS = ["SchemaVersion", "MappedFluorochromes"]


def main(full_fcs_path: Path, output_fcs_path: Path) -> None:
    """Write the first N_EVENTS events, COLUMNS and reduced BD metadata."""
    fcs = flowio.FlowData(full_fcs_path)
    col_idx = [fcs.pnn_labels.index(name) for name in COLUMNS]
    events = fcs.as_array(preprocess=False)[:N_EVENTS, col_idx].astype(np.float32)

    metadata = {key: fcs.text[key] for key in KEYWORDS if key in fcs.text}
    config = json.loads(fcs.text[DATA_RECORD])["RecordingConfiguration"]
    metadata[DATA_RECORD] = json.dumps(
        {"RecordingConfiguration": {k: config[k] for k in DATA_RECORD_FIELDS}}
    )
    with open(output_fcs_path, "wb") as fh:
        flowio.create_fcs(fh, events.ravel(), COLUMNS, metadata_dict=metadata)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
