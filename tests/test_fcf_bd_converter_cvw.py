"""Smoke tests of the converter with `.cvw` input, see `tests/local_data.py`.

The main test converts the first events of each recording and spot-checks a few
ROIs against the vendor TIFFs. The mosaic machinery is shared with the TIFF input
and tested in `test_fcf_bd_converter.py`.
"""

from pathlib import Path

import pytest
from ngio import open_ome_zarr_container

from fcf_ome_zarr.converters.fcf_bd_converter import fcf_bd_converter
from fcf_ome_zarr.converters.utils import (
    AdvancedBDConverterParameters,
    CvwInput,
    OutputParameters,
)
from fcf_ome_zarr.utils import sanitize_string
from tests.local_data import (
    CVW_DATASETS,
    MAX_RELATIVE_ERROR,
    N_CONVERTED_EVENTS,
    CvwDataset,
    compared_events,
    read_tiff,
    relative_error,
)

pytestmark = pytest.mark.local_data


@pytest.mark.parametrize("dataset", CVW_DATASETS, ids=lambda d: d.name)
def test_cvw_input_matches_tiffs(tmp_path: Path, dataset: CvwDataset):
    dataset.skip_if_missing()
    result = fcf_bd_converter(
        input_parameters=CvwInput(input_path=str(dataset.cvw_path)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            output=OutputParameters(dtype="float32"),
            convert_first_n_events=N_CONVERTED_EVENTS,
        ),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    ome_zarr = open_ome_zarr_container(zarr_url)
    image = ome_zarr.get_image()
    rois = ome_zarr.get_roi_table("FOV_ROI_table").rois()

    # Named after the .cvw file, one ROI per event, pixel size of the TIFF exports
    assert Path(zarr_url).name == f"{sanitize_string(dataset.name)}.ome.zarr"
    assert [roi.name for roi in rois] == [str(i) for i in range(N_CONVERTED_EVENTS)]
    assert image.pixel_size.y == pytest.approx(60 / 104 / 1.2)
    assert image.pixel_size.x == pytest.approx(60 / 104)
    # The FCS file next to the .cvw file is found automatically
    assert "fcs_events" in ome_zarr.list_tables()

    for event, tiff_path in compared_events(dataset.tiff_dir, N_CONVERTED_EVENTS):
        expected = read_tiff(tiff_path)
        roi_data = image.get_roi_as_numpy(rois[event])

        assert roi_data.shape == expected.shape
        error = relative_error(roi_data, expected)
        assert error <= MAX_RELATIVE_ERROR, f"event {event}: relative error {error}"


@pytest.mark.parametrize(
    "dataset", [d for d in CVW_DATASETS if d.empty_events], ids=lambda d: d.name
)
def test_events_without_waveform_are_skipped(
    tmp_path: Path, dataset: CvwDataset, caplog: pytest.LogCaptureFixture
):
    dataset.skip_if_missing()
    # Up to the event after the last empty one
    n_events = max(dataset.empty_events) + 2
    result = fcf_bd_converter(
        input_parameters=CvwInput(input_path=str(dataset.cvw_path)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(
            convert_first_n_events=n_events
        ),
    )
    ome_zarr = open_ome_zarr_container(result["image_list_updates"][0]["zarr_url"])
    rois = ome_zarr.get_roi_table("FOV_ROI_table").rois()

    # ROIs are named after the event index, without the empty events
    assert [roi.name for roi in rois] == [
        str(i) for i in range(n_events) if i not in dataset.empty_events
    ]
    assert f"events {list(dataset.empty_events)} have no image" in caplog.text


@pytest.mark.parametrize("dataset", CVW_DATASETS, ids=lambda d: d.name)
def test_convert_first_n_events_skips_remaining_events(
    tmp_path: Path, dataset: CvwDataset
):
    dataset.skip_if_missing()
    result = fcf_bd_converter(
        input_parameters=CvwInput(input_path=str(dataset.cvw_path)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(convert_first_n_events=3),
    )
    zarr_url = result["image_list_updates"][0]["zarr_url"]
    rois = open_ome_zarr_container(zarr_url).get_roi_table("FOV_ROI_table").rois()

    assert [roi.name for roi in rois] == ["0", "1", "2"]


def test_cvw_folder_converts_each_file(tmp_path: Path):
    datasets = [d for d in CVW_DATASETS if d.cvw_path.exists()]
    if len(datasets) < 2:
        pytest.skip("Fewer than two local .cvw recordings found")
    # Folder with the .cvw and FCS files of each recording
    cvw_dir = tmp_path / "recordings"
    cvw_dir.mkdir()
    for dataset in datasets:
        for path in (dataset.cvw_path, dataset.cvw_path.with_suffix(".fcs")):
            (cvw_dir / path.name).symlink_to(path)

    result = fcf_bd_converter(
        input_parameters=CvwInput(input_path=str(cvw_dir)),
        zarr_dir=str(tmp_path),
        advanced_parameters=AdvancedBDConverterParameters(convert_first_n_events=3),
    )

    # One OME-Zarr per .cvw file, in sorted order, each with its FCS events
    zarr_urls = [update["zarr_url"] for update in result["image_list_updates"]]
    expected_names = sorted(sanitize_string(d.name) for d in datasets)
    assert [Path(url).name for url in zarr_urls] == [
        f"{name}.ome.zarr" for name in expected_names
    ]
    for zarr_url in zarr_urls:
        assert "fcs_events" in open_ome_zarr_container(zarr_url).list_tables()
