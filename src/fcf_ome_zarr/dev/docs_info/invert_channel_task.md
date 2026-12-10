### Purpose
- Invert one channel of the mosaic image, selected by label, and add it as a new channel "<label>_inv".
- The channel is inverted around its background c as max(0, c - x). By default, c is the median of the channel over the FOVs, leaving out the padding between FOVs, read from the "FOV_histogram_table". It can also be the mean or a percentile of the channel, or a custom value.
- Only the FOVs of the "FOV_ROI_table" are inverted; the padding between FOVs stays 0.
- The image is processed one block of the "processing_ROI_table" at a time.

### Outputs
- The input image, rewritten in place with the extra "<label>_inv" channel; labels, tables and FCS metadata are kept
- A "<label>_inv" column in the "FOV_histogram_table", from which the window of the new channel is set
