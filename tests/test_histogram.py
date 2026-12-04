import numpy as np
import pytest

from fcf_ome_zarr.histogram import FovHistogram


def test_nan_values_raise():
    histogram = FovHistogram(["a"], "float32")
    pixels = np.array([0.0, np.nan], dtype=np.float32)

    with pytest.raises(ValueError, match="NaN"):
        histogram.add("a", pixels)
