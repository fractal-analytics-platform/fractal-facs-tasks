### Purpose
- Convert data from BD S8 and A8 Flow Cytometers to OME-Zarr format.
- Supports TIFFs or CVW files.

### Outputs
- A single mosaic OME-Zarr file containing all converted images.
- A "FOV_ROI_table" with one ROI per image, and a "processing_ROI_table" with blocks of whole images, to run downstream tasks block by block.
- A "FOV_histogram_table" with the histogram of each channel over the images only, without the padding between them.
- By default, images are converted to uint16 (values clipped to [0, 8] and scaled to the full uint16 range)
- If an FCS file is provided, the raw values of all events are saved in an "fcs_events" feature table, and the keyword metadata values are saved in an "fcs_metadata.json".
