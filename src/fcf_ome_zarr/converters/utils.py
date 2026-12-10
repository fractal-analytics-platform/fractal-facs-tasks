"""Input parameter models of the BD converter."""

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, PositiveInt

MosaicLayoutType = Literal["column", "row"]
"""Layouts of the images in the mosaic."""

OutputDtype = Literal["uint16", "float32"]
"""Data types the converter can write."""


class CvwInput(BaseModel):
    """BD recording saved as `.cvw` files.

    For each `.cvw` file, the FCS file with the same name next to it is used, and
    the output OME-Zarr is named after the `.cvw` file.
    """

    input_type: Literal["cvw"] = "cvw"
    """Format of the recording."""
    input_path: str
    """
    A `.cvw` file, or a folder: each `.cvw` file directly inside it is converted to
    its own OME-Zarr.
    """


class TiffInput(BaseModel):
    """BD recording exported as TIFF files."""

    input_type: Literal["tiff"] = "tiff"
    """Format of the recording."""
    input_path: str
    """
    Image folder of a single recording, with the TIFF files in its numbered
    subfolders (`<image folder>/00000000/*.tiff`).
    """
    fcs_file_path: Optional[str] = None
    """
    FCS file of the recording, exported by BD FACSChorus. If provided, all its events
    are saved as the "fcs_events" feature table. If None, no events are saved.
    """
    zarr_name: Optional[str] = None
    """
    Name of the output OME-Zarr, without the ".ome.zarr" extension. If None, the
    name of the image folder is used, with special characters replaced by
    underscores.
    """


BDInput = Annotated[CvwInput | TiffInput, Field(discriminator="input_type")]
"""BD recording to convert, either as `.cvw` or as TIFF files."""


class MosaicParameters(BaseModel):
    """How the images are arranged in the mosaic and how it is stored."""

    layout: MosaicLayoutType = "column"
    """
    How the images are placed in the mosaic:
    - `"column"`: images are stacked in columns inside each chunk, with little
      padding.
    - `"row"`: one image per tile of a regular grid, with tiles the size of the
      largest image, filled row by row.
    """
    target_chunk_size: PositiveInt = 1024
    """
    Target size in pixels of the chunks along y and x. Each chunk holds a single
    channel.
    """
    chunks_per_shard: Optional[PositiveInt] = None
    """
    If provided, the chunks are grouped in shards of n x n chunks, with n this value,
    to reduce the number of files. If None, the image is not sharded.
    """
    min_last_chunk_fill: Annotated[float, Field(ge=0, le=1)] = 0.75
    """
    Minimum fraction of the last chunk covered by images for it to be its own ROI
    in the `processing_ROI_table`. Below it, the last chunk is merged with its
    neighbouring chunk.
    """


class OutputParameters(BaseModel):
    """Format of the output OME-Zarr."""

    dtype: OutputDtype = "uint16"
    """
    Data type of the image. "uint16": values are clipped to [0, 8] and scaled
    linearly to the full uint16 range. "float32": original values. We recommend
    uint16, since many processing tasks and display software may not correctly
    support the original data type and range.
    """
    add_z_singleton: bool = False
    """
    Whether to add a singleton Z dimension to the OME-Zarr. This is useful to use some
    of the tools (like the Fractal feature explorer) that require Z singleton
    dimensions.
    """
    fake_a_plate: bool = False
    """
    Whether to create a fake plate structure with a single well "A01" containing the
    mosaic image. This is useful to use some tools that need plates (e.g. Fractal
    feature explorer).
    """


class AdvancedBDConverterParameters(BaseModel):
    """Advanced parameters of the BD converter."""

    mosaic: MosaicParameters = Field(default_factory=MosaicParameters)
    """How the images are arranged in the mosaic and how it is stored."""
    output: OutputParameters = Field(default_factory=OutputParameters)
    """Format of the output OME-Zarr."""
    strict_mode: bool = False
    """
    Whether to raise an error if an expected input is missing, such as the FCS file.
    If False, a warning is logged instead.
    """
    convert_first_n_events: Optional[PositiveInt] = None
    """
    If provided, only the first N events are converted: the first N TIFF files of the
    folder, or the first N events of each `.cvw` file. This is useful for testing with
    fewer events. If None, all events are converted.
    """
