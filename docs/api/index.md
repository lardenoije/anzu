# Python API

Most users run anzu from the command line (`anzu run`) and continue with its outputs in R or Python ([outputs and exports](../exports.md)). The functions on these pages are for those who want to call single steps from Python, for example to quantify extra channels, or to add the full-resolution images to a SpatialData export.

Conventions used throughout:

- Coordinates are in micrometers (µm) in the reference frame: origin at the top-left corner of the Xenium morphology image, x to the right, y down. Names ending in `_px` are in pixels.
- Pixel (row i, column j) has its center at (j + 0.5, i + 0.5); a pixel belongs to a cell if its center lies inside the cell outline.
- A cell is identified by its sample ID plus the Xenium `cell_id`: `cell_key = "<sample_id>:<cell_id>"`.
- Pixel sizes are always read from image metadata, never assumed.

| Page | Modules |
|---|---|
| [Quantification](quantify.md) | `anzu.quantify` |
| [Quality control](qc.md) | `anzu.qc.registration`, `anzu.qc.channels`, `anzu.qc.filters`, `anzu.qc.ids` |
| [Agreement and clustering](analysis.md) | `anzu.agreement`, `anzu.normalize`, `anzu.integrate`, `anzu.refine` |
| [Structures](structures.md) | `anzu.structures`, `anzu.structure_segmentation`, `anzu.structure_distances`, `anzu.structure_qc`, `anzu.structure_curation` |
| [Proximity](proximity.md) | `anzu.proximity` |
| [Exports](export.md) | `anzu.export` |
| [Images, inputs and geometry](io.md) | `anzu.io.images`, `anzu.io.protein`, `anzu.io.xenium`, `anzu.geometry`, `anzu.sources` |
| [Synthetic data](synthetic.md) | `anzu.synthetic` |
