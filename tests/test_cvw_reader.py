"""Tests of the `.cvw` reader, mostly on local recordings, see `tests/local_data.py`."""

from pathlib import Path

import numpy as np
import pytest

from fcf_ome_zarr.readers.cvw import (
    CVW_MAGIC,
    FOOTER_BYTES,
    HEADER_JSON_OFFSET,
    HEADER_N_COLUMNS_OFFSET,
    HEADER_N_EVENTS_OFFSET,
    INDEX_DTYPE,
    SAMPLE_DTYPE,
    WINDOW_SAMPLES,
    CvwFile,
)
from tests.local_data import (
    CVW_DATASETS,
    MAX_RELATIVE_ERROR,
    CvwDataset,
    compared_events,
    read_tiff,
    relative_error,
)

CHANNEL_NAMES = (
    "LightLoss (Imaging)",
    "FSC",
    "SSC (Imaging)",
    "Imaging_BP/534/46/LP/505",
    "Imaging_BP/598/60/LP/570",
    "Imaging_BP/788/225/LP/675",
)


@pytest.fixture(params=CVW_DATASETS, ids=lambda d: d.name)
def dataset(request: pytest.FixtureRequest) -> CvwDataset:
    dataset: CvwDataset = request.param
    dataset.skip_if_missing()
    return dataset


@pytest.fixture
def cvw(dataset: CvwDataset) -> CvwFile:
    return CvwFile(dataset.cvw_path)


@pytest.mark.local_data
def test_parses_header_and_metadata(dataset: CvwDataset, cvw: CvwFile):
    assert cvw.n_columns == dataset.n_columns
    assert len(cvw.event_numbers) == cvw.n_events
    assert cvw.channel_names == CHANNEL_NAMES
    assert (cvw.compensation_matrix is not None) == dataset.has_compensation
    # Pixel size of the vendor TIFF exports
    assert cvw.pixel_size == pytest.approx((60 / 104 / 1.2, 60 / 104))


@pytest.mark.local_data
def test_reconstruction_matches_tiff(dataset: CvwDataset, cvw: CvwFile):
    for event, tiff_path in compared_events(dataset.tiff_dir):
        expected = read_tiff(tiff_path)
        image = cvw.read_image(event)

        assert cvw.image_shape(event) == expected.shape[1:]
        assert image.shape == expected.shape
        assert image.dtype == np.float32
        error = relative_error(image, expected)
        assert error <= MAX_RELATIVE_ERROR, f"event {event}: relative error {error}"


@pytest.mark.local_data
def test_empty_records(dataset: CvwDataset, cvw: CvwFile):
    assert tuple(np.flatnonzero(~cvw.has_waveform)) == dataset.empty_events


@pytest.mark.local_data
def test_missing_pixel_aspect_ratio_raises(cvw: CvwFile):
    del cvw.metadata["lasers"][0]["pixelAspectRatio"]
    with pytest.raises(ValueError, match="pixelAspectRatio"):
        _ = cvw.pixel_size


@pytest.mark.local_data
def test_footer_mismatch_raises(cvw: CvwFile):
    # The file is read-only, so mismatch the in-memory index instead
    cvw._index = cvw._index.copy()
    cvw._index["event_number"][0] += 1
    with pytest.raises(ValueError, match="footer does not match"):
        cvw.raw_waveform(0)


def test_bad_magic_raises(tmp_path: Path):
    path = tmp_path / "fake.cvw"
    path.write_bytes(b"NOTACVW!" + bytes(100))
    with pytest.raises(ValueError, match="bad magic"):
        CvwFile(path)


def _write_index_only_cvw(path: Path, lengths: list[int], n_columns: int = 6) -> None:
    """Write a `.cvw` file with only a header, an index of these record lengths and
    an empty JSON block, without any record.
    """
    index = np.zeros(len(lengths), dtype=INDEX_DTYPE)
    index["length"] = lengths
    json_offset = HEADER_JSON_OFFSET + 8
    header = bytearray(json_offset)
    header[: len(CVW_MAGIC)] = CVW_MAGIC
    header[HEADER_N_COLUMNS_OFFSET : HEADER_N_COLUMNS_OFFSET + 4] = n_columns.to_bytes(
        4, "little"
    )
    header[HEADER_N_EVENTS_OFFSET : HEADER_N_EVENTS_OFFSET + 4] = len(lengths).to_bytes(
        4, "little"
    )
    header[HEADER_JSON_OFFSET:json_offset] = (json_offset + index.nbytes).to_bytes(
        8, "little"
    )
    path.write_bytes(bytes(header) + index.tobytes() + b"{}")


def test_empty_record_has_no_rows(tmp_path: Path):
    # An empty record, and one with the samples of a single image row
    one_row = FOOTER_BYTES + WINDOW_SAMPLES * 6 * SAMPLE_DTYPE.itemsize
    path = tmp_path / "empty_record.cvw"
    _write_index_only_cvw(path, [0, one_row])

    cvw = CvwFile(path)
    np.testing.assert_array_equal(cvw.n_rows, [0, 1])
    np.testing.assert_array_equal(cvw.has_waveform, [False, True])
    with pytest.raises(ValueError, match="event 0 has no waveform"):
        cvw.read_image(0)
