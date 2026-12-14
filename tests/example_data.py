"""Example BD recordings committed in `tests/example_data/`."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fcf_ome_zarr.converters.fcf_bd_converter import fcf_bd_converter
from fcf_ome_zarr.converters.utils import (
    AdvancedBDConverterParameters,
    MosaicParameters,
    TiffInput,
)
from fcf_ome_zarr.fcs import BdRecordingMeta

BD_S8_DIR = Path(__file__).parent / "example_data" / "BD_S8"
BD_A8_DIR = Path(__file__).parent / "example_data" / "BD_A8"

# Paths used for the integration tests.
# Run only on S8 data for now because the OME-Zarr structure is the same.
# S8 example recording, with TIFFs in subfolders as written by the instrument
BD_S8_TIFF_DIR = BD_S8_DIR / "Demo_data_S8_img_extractor"
# FCS file of the S8 example recording, reduced to the 4 imaged events
BD_S8_FCS_PATH = BD_S8_DIR / "Demo recording_10000.fcs"

# Sanitized channel labels from the PageName tags of the example TIFFs.
# The S8 and A8 example TIFFs have the same channels. The raw tags are e.g.
# "LightLoss (Imaging)" and "Imaging_BP/534/46/LP/505".
BD_CHANNEL_LABELS = (
    "LightLoss_Imaging",
    "FSC",
    "SSC_Imaging",
    "Imaging_BP_534_46_LP_505",
    "Imaging_BP_598_60_LP_570",
    "Imaging_BP_788_225_LP_675",
)

# One tile per chunk, so the 4 example images form a 2 x 2 tile mosaic
EXAMPLE_MOSAIC = MosaicParameters(layout="row", target_chunk_size=1)


@dataclass(frozen=True)
class ExampleBDDataset:
    """Example recording with 4 TIFFs and the matching reduced FCS file."""

    tiff_dir: Path
    fcs_path: Path
    # (y, x) size of the 2 x 2 mosaic with EXAMPLE_MOSAIC, set by the largest TIFF
    mosaic_size: tuple[int, int]
    # Raw values of event 1 in the full FCS export
    fcs_event_1: dict[str, float | int]
    # BD metadata of the FCS file
    recording: BdRecordingMeta


EXAMPLE_BD_DATASETS = {
    # TIFFs from the standalone image extractor: one 3D (c, y, x) series per file
    "BD_S8": ExampleBDDataset(
        tiff_dir=BD_S8_TIFF_DIR,
        fcs_path=BD_S8_FCS_PATH,
        mosaic_size=(146, 208),
        fcs_event_1={
            "Size (FSC)": 1179,
            "SpectralEventWidth": 4675,
            "Time": 0.41319016,
            "PhaseOffset": 252,
            "WaveformPresent": 1,
        },
        recording=BdRecordingMeta(
            instrument="FACSDiscover S8",
            chorus_version="5.4.0.0",
            schema_version="1.6.0.0",
            start_time=datetime(2025, 9, 5, 8, 44, 19, tzinfo=UTC),
            imaging_stains={"Imaging_BP_534_46_LP_505": "SYBR24*"},
        ),
    ),
    # TIFFs from the FlowJo plugin: one 2D (y, x) series per page
    "BD_A8": ExampleBDDataset(
        tiff_dir=BD_A8_DIR / "B01-Exp unstimulated fully stained_001_images_flowjo",
        fcs_path=BD_A8_DIR / "B01-Exp unstimulated fully stained_001.fcs",
        mosaic_size=(178, 208),
        fcs_event_1={
            "Size (FSC)": 1410,
            "SpectralEventWidth": 5684,
            "Time": 4.32101488,
            "PhaseOffset": 0,
            "WaveformPresent": 1,
        },
        recording=BdRecordingMeta(
            instrument="FACSDiscover A8",
            chorus_version="6.5.0",
            schema_version="1.28.1.0",
            start_time=datetime(2026, 8, 11, 13, 13, 15, tzinfo=UTC),
            plate_id="Plate_001",
            well_id="B01",
            imaging_stains={
                "Imaging_BP_534_46_LP_505": "FITC",
                "Imaging_BP_598_60_LP_570": "pHrodo red*",
                "Imaging_BP_788_225_LP_675": "DRAQ5 blue*",
            },
        ),
    ),
}


def convert_bd_s8(
    zarr_dir: Path,
    *,
    fcs_file_path: Path | None = None,
    advanced_parameters: AdvancedBDConverterParameters | None = None,
) -> str:
    """Convert the S8 example TIFFs and return the zarr url."""
    result = fcf_bd_converter(
        input_parameters=TiffInput(
            input_path=str(BD_S8_TIFF_DIR),
            fcs_file_path=None if fcs_file_path is None else str(fcs_file_path),
        ),
        zarr_dir=str(zarr_dir),
        advanced_parameters=advanced_parameters or AdvancedBDConverterParameters(),
    )
    return result["image_list_updates"][0]["zarr_url"]
