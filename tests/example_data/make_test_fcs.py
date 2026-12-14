"""Write a small test FCS file from a full BD S8 or A8 FCS export.

The full exports (~17 MB, 10000 events x 418 parameters) are too big to commit.
This keeps only the first events, matching the example TIFFs, a few parameters,
the imaging features of all channels and pairs, and the unmixed stains. The raw
values are written as float32, so they are bit-identical to the source. The
parameters keep their `$PnDATATYPE` and `$PnR`, needed to read back the integer ones.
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
    "ImgB1 (535)-A",
    "B2 (515)-A",
    # Integer parameters
    "PhaseOffset",
    "WaveformPresent",
]
# Imaging features also kept, for all channels and channel pairs
FEATURE_PREFIXES = ("Total Intensity (", "Delta CoM (", "Correlation (")
# Keyword listing the unmixed stains, e.g. "FITC-A,PE-A", also kept
UNMIXED_KEYWORD = "bdspectral unmixed"
# Kept when present: plate and well are only written for plate recordings, the
# unmixed stains for unmixed recordings
KEYWORDS = ["cyt", "creator", "begindatetime", "plateid", "wellid", UNMIXED_KEYWORD]
DATA_RECORD = "bdchorusdatarecord"
DATA_RECORD_FIELDS = ["SchemaVersion", "MappedFluorochromes"]
# Reduced to the fields read, and DynamicParameters to the kept columns
PARAMETER_RECORD_FIELDS = [
    "LaserFilterMirrorId",
    "DetectorKind",
    "DetectorName",
    "FluorName",
]
DYNAMIC_PARAMETER_FIELDS = ["Id", "Kind", "MeasurementIds"]


def kept_columns(fcs: flowio.FlowData) -> list[str]:
    """COLUMNS, then the kept imaging features and unmixed stains, in file order."""
    unmixed = fcs.text.get(UNMIXED_KEYWORD, "").split(",")
    return COLUMNS + [
        name
        for name in fcs.pnn_labels
        if name not in COLUMNS
        and (name.startswith(FEATURE_PREFIXES) or name in unmixed)
    ]


def main(full_fcs_path: Path, output_fcs_path: Path) -> None:
    """Write the first N_EVENTS events, the kept columns and reduced BD metadata."""
    fcs = flowio.FlowData(full_fcs_path)
    columns = kept_columns(fcs)
    col_idx = [fcs.pnn_labels.index(name) for name in columns]
    events = fcs.as_array(preprocess=False)[:N_EVENTS, col_idx].astype(np.float32)

    metadata = {key: fcs.text[key] for key in KEYWORDS if key in fcs.text}
    # Data type and range of each parameter, renumbered as kept
    for new_n, old_idx in enumerate(col_idx, start=1):
        datatype = fcs.text.get(f"p{old_idx + 1}datatype")
        if datatype is not None:
            metadata[f"p{new_n}datatype"] = datatype
            metadata[f"p{new_n}r"] = fcs.text[f"p{old_idx + 1}r"]
    config = json.loads(fcs.text[DATA_RECORD])["RecordingConfiguration"]
    reduced = {k: config[k] for k in DATA_RECORD_FIELDS}
    reduced["ParameterRecords"] = [
        {k: r[k] for k in PARAMETER_RECORD_FIELDS} for r in config["ParameterRecords"]
    ]
    reduced["DynamicParameters"] = [
        {k: p[k] for k in DYNAMIC_PARAMETER_FIELDS}
        for p in config["DynamicParameters"]
        if p["Id"] in columns
    ]
    metadata[DATA_RECORD] = json.dumps({"RecordingConfiguration": reduced})
    with open(output_fcs_path, "wb") as fh:
        flowio.create_fcs(fh, events.ravel(), columns, metadata_dict=metadata)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
