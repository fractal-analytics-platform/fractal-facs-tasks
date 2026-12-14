"""Constants shared across tasks."""

from typing import Final

# Backend used for all tables written by these tasks.
TABLE_BACKEND: Final = "parquet"

# Tables written by the converter
# One ROI per TIFF; each FOV holds a single FCS event
FOV_ROI_TABLE: Final = "FOV_ROI_table"
IMAGE_ROI_TABLE: Final = "image_ROI_table"
# Blocks of whole FOVs, to run downstream tasks block by block
PROCESSING_ROI_TABLE: Final = "processing_ROI_table"
FCS_EVENTS_TABLE: Final = "fcs_events"
# Per-channel histogram of the FOV pixels, without the padding between FOVs
FOV_HISTOGRAM_TABLE: Final = "FOV_histogram_table"

# Default names of the tables written by the measurement tasks
REGION_PROPS_TABLE: Final = "region_props_features"
JOINED_FEATURES_TABLE: Final = "joined_features"

# Column of the FOV histogram table holding the start value of each bin
HISTOGRAM_BIN_COLUMN: Final = "bin_start"
# Number of histogram bins of float32 images, evenly spaced over
# [-UINT16_MAX_INTENSITY, UINT16_MAX_INTENSITY]
FLOAT_HISTOGRAM_N_BINS: Final = 65536

# Start and end percentiles of the channel windows shown by viewers
WINDOW_PERCENTILES: Final = (0.05, 99.995)

# Column linking tables to FCS events, i.e. the event position in the FCS file
EVENT_INDEX_KEY: Final = "event_index"

# OME-NGFF version of the OME-Zarrs written by these tasks
NGFF_VERSION: Final = "0.5"

# Float intensity mapped to the uint16 maximum when converting to uint16
UINT16_MAX_INTENSITY: Final = 8.0
