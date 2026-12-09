import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
import tifffile

from fcf_ome_zarr.converters.fcf_bd_converter import fcf_bd_converter
from fcf_ome_zarr.converters.utils import AdvancedBDConverterParameters
from tests.example_data import BD_S8_TIFF_DIR, EXAMPLE_MOSAIC


@pytest.fixture
def convert_bd_s8(tmp_path: Path) -> Callable[..., str]:
    """Factory converting the S8 example TIFFs without a plate.

    Keyword arguments other than `fcs_file_path` and `zarr_name` are advanced
    parameters (e.g. `mosaic`, `output`). `EXAMPLE_MOSAIC` is used unless
    `mosaic` is given. Returns the zarr url.
    """

    def _convert(
        *, fcs_file_path: str | None = None, zarr_name: str | None = None, **advanced
    ) -> str:
        advanced.setdefault("mosaic", EXAMPLE_MOSAIC)
        result = fcf_bd_converter(
            input_path=str(BD_S8_TIFF_DIR),
            zarr_dir=str(tmp_path),
            fcs_file_path=fcs_file_path,
            zarr_name=zarr_name,
            advanced_parameters=AdvancedBDConverterParameters(**advanced),
        )
        return result["image_list_updates"][0]["zarr_url"]

    return _convert


@pytest.fixture
def mixed_tiff_dir(tmp_path: Path) -> Path:
    """Copy of the example data plus a single-page TIFF without metadata."""
    mixed_dir = tmp_path / "mixed_tiffs"
    shutil.copytree(BD_S8_TIFF_DIR, mixed_dir)
    tifffile.imwrite(mixed_dir / "bare.tif", np.zeros((20, 30), dtype=np.uint8))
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
