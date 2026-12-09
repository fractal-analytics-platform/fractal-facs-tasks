### Purpose
- Measures the objects of a label image: morphology, per-channel intensity and proxies of the BD CellView image features.
- Links each object to the FCS event of its FOV.

### Outputs
- A feature table with one row per object and its FCS event in the `event_index` column.
- A `<output_table_name>_segmentation_errors` table listing the objects that are not within a single FOV, which arise from segmentation errors and are left out of the feature table.
- With `strict` enabled, the task fails on any detected segmentation error instead of logging a warning.
