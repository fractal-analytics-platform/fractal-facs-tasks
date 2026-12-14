### Purpose
- Joins each object measured by the Region Props Features task to the parameters of its FCS event.
- Names the image and FCS features alike when applicable, to compare them directly.

### Outputs
- A feature table with one row per object: its region props features prefixed with `IMG_`, and the parameters of its FCS event prefixed with `FCS_`.
- Columns are named `<feature>-<channel>`, using the stain of stained channels, e.g. `IMG_intensity_total-FITC` and `FCS_intensity_total-FITC`.
- The `n_labels` column counts the objects of each FCS event. The FCS parameters of an event are repeated for each of its objects.
- A tidy table, named after the feature table with the `_tidy` suffix, with the same values in one row per object and feature. Its `source` (`IMG` or `FCS`), `feature`, `channel_1` and `channel_2` columns describe each feature, to filter and group features without parsing column names.
