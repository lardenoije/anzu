# Structures: distances, censoring and curation

anzu can measure each cell's distance to stained structures in the same section, such as amyloid plaques. This page explains how objects become structures, what censoring means for the distances, and how to correct the result by hand. The settings are in the [configuration reference](configuration.md) (`structures.settings.<name>` and the `structures` entries of each sample); the files are described in [Outputs and exports](exports.md). How cell types and transcripts are spread by distance to the structures is on [Proximity to structures](proximity.md).

## Kept, censoring and removed objects

anzu finds the structures within the stained region (the tissue where the stain was acquired) and flags objects that are too small (`below_min_area`), at the tissue edge (`tissue_edge`), very large (`too_large`) or elongated (`elongated`), and objects with large holes, shaped like a ring (`vessel_like`). Every object then has one of three roles:

| Role | What it means for the cells nearby |
|---|---|
| **kept** | A structure. Each cell gets its distance to the nearest kept structure. |
| **censoring** | Not a structure, but it may be one, such as a structure cut by the tissue edge. It is treated like unstained tissue. A cell closer to it than to the nearest kept structure is **censored**. |
| **removed** | As if the object were not there. Cells nearby get their distance to the next kept structure and are not flagged. |

A censored cell still has its distance columns: the distance to the nearest kept structure. Because a structure could lie closer (in unstained tissue, or as the censoring object itself), that distance is an upper bound, not the true distance. The cell is flagged in `<name>_censored`, and:

- it is left out of the density by distance, together with the tissue that is closer to unstained tissue or a censoring object than to any kept structure;
- it should be left out of your own analyses that use the distances (filter on `<name>_censored == FALSE` in R, or `~obs["<name>_censored"]` in Python).

Removing an object instead of censoring it gives the cells around it a larger distance than they may have, if the object was a real structure. So let objects that may be structures censor, and remove only what surely is not one.

## What each flag does: `flag_actions`

The setting `flag_actions` gives each flag an action: `keep` (the object is a structure), `censor` or `remove`. An object with several flags takes the strictest action (remove, then censor, then keep); an object without flags is kept. The defaults:

```yaml
structures:
  settings:
    plaques:
      flag_actions:
        below_min_area: remove
        tissue_edge: censor
        too_large: keep
        elongated: keep
        vessel_like: keep
```

The defaults leave out only what is likely a technical artifact in any stain. Small objects are removed, because there are many of them, mostly specks just above the threshold, and censoring around each would censor many cells for little reason. Objects at the tissue edge censor, because stains often collect there and structures are cut. Size and shape are recorded but not acted on: a long, large or ring-shaped object may be a fold in one stain and exactly the structure of interest (a vessel, a fiber) in another. Look for folds and debris in the galleries, and correct single ones with a [curation file](#correcting-single-objects-the-curation-file).

Flags left out of `flag_actions` keep their default, so `flag_actions: {elongated: censor}` changes only elongated objects. A small object that is also elongated is then still removed, since the strictest action counts.

One object counts as one structure. In a stain of connected structures, such as a vessel network, an object can be very long, and it censors as a whole when any part of it reaches the tissue edge; set `tissue_edge: keep` if that leaves out too much.

## Large structures: `background_um`

Before thresholding, anzu subtracts the slowly changing tissue background, a median over `background_um` (100 µm). The inside of a solid structure wider than about half of that counts as background too, and is lost. Set `background_um` to more than twice the width of the widest solid structure (for example `background_um: 500` for structures up to 250 µm wide), or to 0 when the background is even. Walls around a lumen are narrow, so large vessels are found with the default.

## Stains that label more than the structure

Some stains label more than the structure of interest. Dyes that bind amyloid plaques, for example, can also bind neurofibrillary tangles, neuropil threads and amyloid in vessel walls. The default threshold (`triangle`) then picks up many small, thin objects. Signs of this are a gallery of random kept objects that shows mostly fibers, a median area close to `min_area_um2`, and the warning that the number of structures changes more than twofold around the threshold. What helps:

- a higher threshold: compare the candidates in `tables/structure_sensitivity.csv`, for example `threshold: mad` with `mad_k: 12`;
- a larger `min_area_um2`;
- the flags for size and shape, when these tell the structure of interest from the rest;
- a curation file for single objects, or outlines made or cleaned by hand, given as ready-made outlines (below). Ready-made outlines are used as they are: every one counts as a structure, unless the curation file or its class says `censor`.

For example, for amyloid plaques in tissue that also has amyloid in vessel walls (cerebral amyloid angiopathy), where plaques are round and at most a few thousand µm²:

```yaml
structures:
  settings:
    plaques:
      max_area_um2: 2000
      max_axis_ratio: 4
      flag_actions: {too_large: censor, elongated: censor, vessel_like: censor}
      note: >-
        Filters and censoring target extracellular plaques and limit interference from
        cerebral amyloid angiopathy.
```

Size and shape only approximate this: a vessel cut across can be as small and round as a plaque, and a large plaque can be flagged. Check the galleries and correct single objects. The `note` is shown in the report, next to the filters and actions used.

## Filtering later instead

The flags stay in the tables whatever their action: every object's flags are in the `flags` column of `tables/structures.parquet`, and each cell gets the area and flags of its nearest kept structure (`<name>_nearest_area_um2`, `<name>_nearest_flags`) and its distance to the nearest censoring tissue (`<name>_censor_dist_um`). So instead of tuning the filters for one section, you can set some flags to `keep` and decide later, in R or Python, which cells to use. For example, with `vessel_like: keep`, leave out cells whose nearest structure is vessel-like:

```r
cells <- subset(cells, !grepl("vessel_like", plaques_nearest_flags))
```

A cell is censored when `<name>_censor_dist_um` is below `<name>_centroid_dist_um`; a stricter rule, such as a margin of 10 µm, can be applied the same way.

The report lists, per sample, how many objects have each flag and how many censor, and the galleries mark censoring objects with "censors".

## Correcting single objects: the curation file

Every run writes a curation template per sample and structure name to `structures/curation/<sample>_<name>.csv`: one row per object with its `structure_id`, the `segmentation` fingerprint, its `role`, `decision` (the flags that set its role), `flags`, area and centroid, and an empty `action` column.

1. Copy the template to a place of your own, or edit it where it is: anzu does not replace a file you changed (see [Files you edit](#files-you-edit-in-the-output-folder)).
2. Fill in `action` for the objects to change: `keep` (make it a structure), `censor` or `remove`. Leave the other rows empty.
3. Give the file in the sample's structure entry:

```yaml
samples:
  - id: S1
    structures:
      - name: plaques
        image: /path/to/abeta.ome.tif
        channel: Abeta
        curation: /path/to/plaques_curation.csv
```

4. Run `anzu structures` (or `anzu run`) again.

Structure IDs are numbered by the segmentation, so the same ID can name another object after the threshold or a segmentation setting changes. The `segmentation` column holds a fingerprint of the segmentation the file was made for. When it does not match the current one, anzu stops with a message instead of applying the actions to the wrong objects; curate the new template then. Changing only the filters or the roles keeps the fingerprint. One file can hold several samples and structure names: each entry uses its own rows.

## Editing the outlines, for example in QuPath

For larger changes (redrawing outlines, adding missed structures, correcting the stained region), anzu writes a GeoJSON file per sample and structure name for editing in an image viewer: `structures/editing/<sample>_<name>.geojson`. It follows the conventions of [QuPath](https://qupath.github.io), which this section uses as the example; any tool that reads and writes GeoJSON in image pixels, with the class in `properties.classification.name`, works as well. The file holds annotations of three classes:

- `<name>` (for example `plaques`): the kept structures;
- `<name> censoring`: the censoring objects;
- `stained region`: the stained region.

Its coordinates are pixels of the reference image (the Xenium morphology image), because QuPath (like most image viewers) reads GeoJSON coordinates as pixels of the image it has open. Open the structure image in QuPath when it was registered onto the Xenium image grid (`placement: reference_grid`), or the Xenium morphology image otherwise, and import the file (File > Import objects, or drag it onto the image). Edit, delete or draw annotations, keeping the class names, then export all annotations as GeoJSON (File > Export objects as GeoJSON). Give the exported file back as ready-made outlines:

```yaml
      - name: plaques
        polygons: /path/to/plaques_edited.geojson
        polygon_units: reference_px
        image: /path/to/abeta.ome.tif      # optional: the stain still gives the stained
        channel: Abeta                     # region, the censoring and the registration check
        stained_region: /path/to/plaques_edited.geojson   # optional: the edited region
```

With ready-made outlines, anzu does not segment or filter: features of class `<name>` (or without a class) are kept structures and `<name> censoring` are censoring objects; other classes are ignored. When no outline has these classes and the file has a single class of its own (for example `Amyloid plaque`), that class is used, and `anzu inspect` says so; with several other classes the inspection fails and lists them. Their flags are still recorded, for filtering later.

The stained region decides where distances are measured, and unstained tissue outside it censors. Without a stain and without `stained_region`, all tissue counts as stained and nothing is censored by unstained tissue, so give at least one of the two when part of the section was not stained. `stained_region` replaces the region anzu finds; it can be a GeoJSON file (the `stained region` features when the file has classes) or a binary mask TIFF on the reference grid.

The masks anzu uses are in `structures/masks/<sample>_<name>.ome.tif` (tissue, stained region, unstained tissue, everything that censors, and the censoring structures), and open in Fiji, QuPath or napari at the right scale.

## Files you edit in the output folder

Each run of `anzu structures` replaces the files it wrote in `structures/` and its figures, and deletes those of samples and structure names that are no longer in the configuration. It keeps a record of these files with a checksum of their content (`structures/written_files.json`), and only deletes files that are in the record and did not change since. These files always stay as they are:

- files you edited, files you put there yourself, and files that anzu has no permission to read;
- input files in the configuration (such as `curation`, `polygons`, `mask` or `stained_region`), also when you did not change them.

When a kept file has the name of one that anzu needs to write, anzu writes its own version next to it with `_new` in the name, for example `structures/curation/S1_plaques_new.csv`, and replaces that one on the next run. The proximity step and the SpatialData export read anzu's version, not the edited file: to use your changes, give the file in the configuration. The report lists the kept files and the `_new` files. To go back to the usual names, delete or move the kept files and run the step again. Figures are the exception: an edited figure that anzu draws again is replaced, so save edited figures under another name.

If you edit or delete a mask, a label image or `structures/<name>.geojson` that anzu wrote, its own version no longer exists. `anzu run` then runs the structures step again, and the steps that follow it: your edited file stays, and anzu writes its version with `_new` in the name. The plan names the file. The outlines count only when `spatialdata` is in `export.formats`, since only that export reads them. The curation templates, the files in `structures/editing/` and the figures never cause a rerun, because no later step reads them. The proximity step or the export run by itself stops with a failed check that names the file; run `anzu structures` first, or use `anzu run`. Both also stop when the structures step was stopped halfway, since its files are then incomplete.

When the output folder has files but no record, or the record cannot be read, anzu does not know which files are its own. It then keeps every file in `structures/`, lists them in a warning, and writes `_new` versions where names clash. The later steps do not use a file without a record: `anzu run` runs the structures step again, and the proximity step or the SpatialData export by itself stops with a failed check.

While it works, anzu keeps temporary files in folders called `.anzu_tmp_...` in `structures/` and `figures/`. When a run is killed they stay behind, and the next `anzu run`, `anzu structures` or `anzu proximity` removes them, except folders that another running anzu process uses.
