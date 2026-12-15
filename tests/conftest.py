import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
import tifffile

from fcf_ome_zarr.readers.cvw import (
    CVW_MAGIC,
    HEADER_JSON_OFFSET,
    HEADER_N_COLUMNS_OFFSET,
    HEADER_N_EVENTS_OFFSET,
    INDEX_DTYPE,
)
from tests.example_data import BD_S8_TIFF_DIR


@pytest.fixture
def mixed_tiff_dir(tmp_path: Path) -> Path:
    """Copy of the example data plus a single-page TIFF without metadata.

    The extra TIFF is in its own subfolder, which sorts last, and is the next
    event after the example TIFFs.
    """
    mixed_dir = tmp_path / "mixed_tiffs"
    shutil.copytree(BD_S8_TIFF_DIR, mixed_dir)
    (mixed_dir / "99999999").mkdir()
    tifffile.imwrite(
        mixed_dir / "99999999" / "bare_00000004.tif",
        np.zeros((20, 30), dtype=np.uint8),
    )
    return mixed_dir


@pytest.fixture
def make_tiff(tmp_path: Path) -> Callable[..., Path]:
    """Factory writing a multi-page TIFF, one page per channel.

    The pixel size is given as (y, x) in micrometers. If None, the TIFF is
    written without resolution metadata. If page_names is given, each page
    gets the matching PageName tag (one name per channel).
    """

    def _make_tiff(
        name: str,
        shape: tuple[int, int, int] = (6, 20, 30),
        pixel_size: tuple[float, float] | None = (2.0, 4.0),
        page_names: Sequence[str] | None = None,
    ) -> Path:
        tif_path = tmp_path / name
        tif_path.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {}
        if pixel_size is not None:
            # Resolution is stored as (x, y) pixels per centimeter
            kwargs["resolution"] = (1e4 / pixel_size[1], 1e4 / pixel_size[0])
            kwargs["resolutionunit"] = "CENTIMETER"
        data = np.zeros(shape, dtype=np.float32)
        if page_names is None:
            tifffile.imwrite(tif_path, data, photometric="minisblack", **kwargs)
            return tif_path

        with tifffile.TiffWriter(tif_path) as tif:
            for page, page_name in zip(data, page_names, strict=True):
                tif.write(
                    page,
                    photometric="minisblack",
                    # 285 is the PageName tag
                    extratags=[(285, "s", 0, page_name, True)],
                    **kwargs,
                )
        return tif_path

    return _make_tiff


@pytest.fixture
def make_index_only_cvw(tmp_path: Path) -> Callable[..., Path]:
    """Factory writing a `.cvw` file with only a header, an index of the given
    record lengths and an empty JSON block, without any record.
    """

    def _make_index_only_cvw(
        name: str, lengths: Sequence[int], n_columns: int = 6
    ) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        index = np.zeros(len(lengths), dtype=INDEX_DTYPE)
        index["length"] = lengths
        json_offset = HEADER_JSON_OFFSET + 8
        header = bytearray(json_offset)
        header[: len(CVW_MAGIC)] = CVW_MAGIC
        header[HEADER_N_COLUMNS_OFFSET : HEADER_N_COLUMNS_OFFSET + 4] = (
            n_columns.to_bytes(4, "little")
        )
        header[HEADER_N_EVENTS_OFFSET : HEADER_N_EVENTS_OFFSET + 4] = len(
            lengths
        ).to_bytes(4, "little")
        header[HEADER_JSON_OFFSET:json_offset] = (json_offset + index.nbytes).to_bytes(
            8, "little"
        )
        path.write_bytes(bytes(header) + index.tobytes() + b"{}")
        return path

    return _make_index_only_cvw
