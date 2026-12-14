### Purpose
- Convert data from BD S8 and A8 Flow Cytometers to OME-Zarr format.
- Supports TIFFs or CVW files.

### Inputs
- `cvw`: a single `.cvw` file, or a folder: each `.cvw` file in it is converted to its own OME-Zarr. The FCS file with the same name next to each `.cvw` file is used.
- `tiff`: the image folder of a single recording, with the TIFF files in its numbered subfolders (`<image folder>/00000000/*.tiff`). The FCS file is used only if its path is given.

### Outputs
- One mosaic OME-Zarr per recording, containing all its converted images.
- A "FOV_ROI_table" with one ROI per image, and a "processing_ROI_table" with blocks of whole images, to run downstream tasks block by block.
- Events recorded without an image are skipped, with a warning.
- A "FOV_histogram_table" with the histogram of each channel over the images only, without the padding between them.
- By default, images are converted to uint16 (values clipped to [0, 8] and scaled to the full uint16 range)
- If an FCS file is used, the raw values of all events are saved in an "fcs_events" feature table. Its metadata holds the main recording metadata and all FCS keywords.
