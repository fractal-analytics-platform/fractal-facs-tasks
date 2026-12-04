"""Per-channel histogram of the FOV pixels, stored as a table."""

from collections.abc import Sequence
from typing import Self

import numpy as np
import polars as pl
from ngio.tables import GenericTable

from fcf_ome_zarr.constants import (
    FLOAT_HISTOGRAM_N_BINS,
    HISTOGRAM_BIN_COLUMN,
    UINT16_MAX_INTENSITY,
    WINDOW_PERCENTILES,
)
from fcf_ome_zarr.converters.utils import OutputDtype

_FLOAT_BIN_WIDTH = 2 * UINT16_MAX_INTENSITY / FLOAT_HISTOGRAM_N_BINS


class FovHistogram:
    """Per-channel pixel counts of the FOVs, without the padding between them.

    uint16 images have one bin per value. float32 images have
    `FLOAT_HISTOGRAM_N_BINS` bins evenly spaced over
    [-UINT16_MAX_INTENSITY, UINT16_MAX_INTENSITY], and values outside it are
    counted in the edge bins.

    Attributes:
        channel_labels: Channel labels, also the names of the count columns.
        dtype: Data type of the counted images.
        bin_starts: Start value of each bin, in the image dtype.
    """

    def __init__(self, channel_labels: Sequence[str], dtype: OutputDtype) -> None:
        """Empty histogram, with the bins set by the image dtype.

        Args:
            channel_labels: Channel labels of the image.
            dtype: Data type of the image, "uint16" or "float32".
        """
        self.channel_labels = tuple(channel_labels)
        self.dtype = np.dtype(dtype)
        if self.dtype == np.uint16:
            n_bins = np.iinfo(np.uint16).max + 1
            self.bin_starts = np.arange(n_bins, dtype=np.uint16)
        else:
            n_bins = FLOAT_HISTOGRAM_N_BINS
            self.bin_starts = np.linspace(
                -UINT16_MAX_INTENSITY,
                UINT16_MAX_INTENSITY,
                n_bins,
                endpoint=False,
                dtype=np.float32,
            )
        self._counts = np.zeros((len(self.channel_labels), n_bins), dtype=np.int64)

    @classmethod
    def from_table(cls, table: GenericTable) -> Self:
        """Histogram read from a table written by `to_table`."""
        data = table.lazy_frame.collect()
        dtype: OutputDtype = (
            "uint16" if data[HISTOGRAM_BIN_COLUMN].dtype == pl.UInt16 else "float32"
        )
        labels = [label for label in data.columns if label != HISTOGRAM_BIN_COLUMN]
        histogram = cls(labels, dtype)
        histogram._counts = np.stack([data[label].to_numpy() for label in labels])
        return histogram

    def add_channel(self, channel_label: str) -> None:
        """Add a channel with no counts, after the existing ones."""
        self.channel_labels = (*self.channel_labels, channel_label)
        new_counts = np.zeros((1, self._counts.shape[1]), dtype=np.int64)
        self._counts = np.concatenate([self._counts, new_counts])

    def add(self, channel_label: str, pixels: np.ndarray) -> None:
        """Count the pixels of one FOV channel, of any shape, in the histogram dtype."""
        if self.dtype == np.float32:
            if np.isnan(pixels).any():
                raise ValueError("Cannot count NaN values in the histogram")
            # float64, so values close to a bin edge are not rounded into the next bin
            bins = np.floor(
                (pixels.astype(np.float64) + UINT16_MAX_INTENSITY) / _FLOAT_BIN_WIDTH
            )
            # Values outside the range are counted in the edge bins
            indices = np.clip(bins, 0, FLOAT_HISTOGRAM_N_BINS - 1).astype(np.intp)
        else:
            # uint16 values are their own bin indices
            indices = pixels
        c = self.channel_labels.index(channel_label)
        self._counts[c] += np.bincount(indices.ravel(), minlength=self._counts.shape[1])

    def percentile(self, channel_label: str, q: float) -> float:
        """q-th percentile of a channel, as the start of the bin it falls in.

        Exact for uint16, as `np.percentile(..., method="inverted_cdf")`. For
        float32, at most one bin width below the exact value.
        """
        counts = self._counts[self.channel_labels.index(channel_label)]
        cumulative = np.cumsum(counts)
        # First bin reaching q% of the pixels, and holding at least one pixel
        rank = max(q / 100 * cumulative[-1], 1)
        return float(self.bin_starts[np.searchsorted(cumulative, rank)])

    def mean(self, channel_label: str) -> float:
        """Mean of a channel.

        Exact for uint16. For float32, from the bin centres, so at most half a bin
        width from the exact value.
        """
        values = self.bin_starts.astype(np.float64)
        if self.dtype == np.float32:
            values += _FLOAT_BIN_WIDTH / 2
        counts = self._counts[self.channel_labels.index(channel_label)]
        return float(np.average(values, weights=counts))

    def viewer_windows(self) -> list[tuple[float, float]]:
        """Viewer window of each channel, from the `WINDOW_PERCENTILES`."""
        start, end = WINDOW_PERCENTILES
        return [
            (self.percentile(label, start), self.percentile(label, end))
            for label in self.channel_labels
        ]

    def to_table(self) -> GenericTable:
        """Table with the bin start column and one count column per channel."""
        columns = [
            pl.Series(HISTOGRAM_BIN_COLUMN, self.bin_starts),
            *(
                pl.Series(label, counts)
                for label, counts in zip(self.channel_labels, self._counts, strict=True)
            ),
        ]
        return GenericTable(pl.DataFrame(columns))
