"""Structures: which objects are structures, which censor, and curation.

Every object found (or read from ready-made outlines) gets one of three roles:

- ``kept``: a structure. Cells get their distance to the nearest kept structure.
- ``censoring``: not a structure, but it may be one (for example a structure cut by the
  tissue edge, or in a plaque stain a vessel with amyloid in its wall). It is treated like
  unstained tissue: a cell closer to it than to the nearest kept structure is censored.
  Such a cell keeps its distance to the nearest kept structure, flagged as censored: a
  structure could lie closer, so the distance is an upper bound. Censored cells, and the
  tissue closer to censoring objects than to any kept structure, are left out of the
  density by distance.
- ``removed``: as if the object were not there. Cells nearby get their distance to the
  next kept structure and are not flagged.

Objects get flags (too small, at the tissue edge, too large, elongated, vessel-like); the
setting ``flag_actions`` says which role each flag leads to, and a curation file can change
roles object by object. The flags stay in the tables whatever the role, so they can also be
kept and used to filter later. A curation file names structure IDs,
which are numbered by the segmentation; it carries the segmentation's fingerprint, so a
file made for another segmentation (another threshold, say) is refused rather than applied
to the wrong objects.

This module also writes and reads the files for editing the outlines in an image viewer
such as QuPath: GeoJSON with outlines and regions in pixels of the reference image (viewers
like QuPath read GeoJSON coordinates as pixels of the image they have open), with a class
per kind of object written the way QuPath writes classes.

Coordinates are µm in the reference frame unless a name ends in ``_px``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.affinity import scale
from shapely.geometry import mapping, shape
from shapely.validation import make_valid

#: Actions a curation file can give an object.
CURATION_ACTIONS: tuple[str, ...] = ("keep", "censor", "remove")

#: Order of strictness of the actions: an object with flags of several actions takes the
#: strictest.
SEVERITY: dict[str, int] = {"keep": 0, "censor": 1, "remove": 2}

#: The role each curation action sets.
ACTION_ROLE: dict[str, str] = {"keep": "kept", "censor": "censoring", "remove": "removed"}

#: Class of the stained region (the tissue where the stain was acquired).
STAINED_REGION_CLASS: str = "stained region"


class CurationError(ValueError):
    """A curation file that cannot be applied to this segmentation."""


def censoring_class(name: str) -> str:
    """Class of the censoring objects of a structure name, e.g. ``plaques censoring``.

    Parameters
    ----------
    name
        Structure name.

    Returns
    -------
    str
        The class name.
    """
    return f"{name} censoring"


def segmentation_id(table: pd.DataFrame) -> str:
    """Fingerprint of a segmentation: which objects exist, with which label and area.

    Structure IDs are numbered by the segmentation (raster order of the objects, or file
    order for ready-made outlines), so a list of IDs only means something for the
    segmentation it was made from. The fingerprint changes when the threshold or any setting
    that changes the objects changes, but not when only the filters or roles change.

    Parameters
    ----------
    table
        Object table with ``label`` and ``area_um2`` (before roles are assigned).

    Returns
    -------
    str
        ``seg-`` and 12 hexadecimal characters (the prefix keeps spreadsheets and CSV
        readers from taking an all-digit fingerprint for a number).
    """
    rows = table[["label", "area_um2"]].sort_values("label")
    text = rows.to_csv(index=False, float_format="%.3f")
    return "seg-" + hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass
class Curation:
    """Curation of one sample and structure name, read from a curation file.

    Parameters
    ----------
    actions
        Action (``keep``, ``censor`` or ``remove``) by structure ID.
    segmentation
        The segmentation fingerprints named in the file's rows (normally one).
    path
        The file, for messages.
    """

    actions: dict[str, str]
    segmentation: set[str]
    path: Path


def read_curation(path: Path, sample_id: str, name: str) -> Curation:
    """Read the rows of a curation file that belong to one sample and structure name.

    The file is a CSV with at least ``structure_id``, ``segmentation`` and ``action``.
    anzu writes a template for every sample and name (``structures/curation/``); edit it
    there or copy it elsewhere. A run keeps a template that was edited or is configured as
    input, and writes its own next to it (:mod:`anzu.structure_files`). One file may hold
    several samples and names: rows of others are ignored. Rows with an empty action are
    ignored too.

    Parameters
    ----------
    path
        The CSV file.
    sample_id, name
        Sample ID and structure name.

    Returns
    -------
    Curation
        The actions of this sample and name.

    Raises
    ------
    CurationError
        When a column is missing or an action is not one of :data:`CURATION_ACTIONS`.
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ("structure_id", "segmentation", "action") if c not in table]
    if missing:
        raise CurationError(
            f"curation file {Path(path).name} lacks the column(s) {', '.join(missing)}; start "
            "from the template in structures/curation/"
        )
    prefix = f"{sample_id}:{name}_"
    table = table[table["structure_id"].str.startswith(prefix)]
    table = table[table["action"].str.strip() != ""]
    actions = table["action"].str.strip().str.lower()
    bad = sorted(set(actions) - set(CURATION_ACTIONS))
    if bad:
        raise CurationError(
            f"curation file {Path(path).name}: unknown action(s) {', '.join(map(repr, bad))}; "
            f"use {', '.join(CURATION_ACTIONS)}"
        )
    return Curation(dict(zip(table["structure_id"], actions, strict=True)),
                    set(table["segmentation"].str.strip()), Path(path))  # fmt: skip


def flag_role(flags: str, flag_actions: dict[str, str]) -> tuple[str, str]:
    """Role and decision of one object from its flags.

    Parameters
    ----------
    flags
        The object's flags joined by ``;`` (empty when none).
    flag_actions
        Action (``keep``, ``censor`` or ``remove``) by flag; flags left out are kept.

    Returns
    -------
    tuple of (str, str)
        The role of the strictest action (``kept``, ``censoring`` or ``removed``), and the
        decision: the flags that did not say keep joined by ``;``, or ``kept``.
    """
    acting = [f for f in flags.split(";") if f and flag_actions.get(f, "keep") != "keep"]
    if not acting:
        return "kept", "kept"
    strictest = max((flag_actions[f] for f in acting), key=SEVERITY.__getitem__)
    return ACTION_ROLE[strictest], ";".join(acting)


def assign_roles(table: pd.DataFrame, flag_actions: dict[str, str],
                 curation: Curation | None = None,
                 preset: dict[int, str] | None = None) -> pd.DataFrame:  # fmt: skip
    """Give every object its role: kept, censoring or removed (see the module docstring).

    In order:

    1. The flags: each flag's action (``flag_actions``); an object with several takes the
       strictest (remove, then censor, then keep), and one without flags is kept. Its
       ``decision`` becomes the flags that did not say keep (``kept`` when none did).
    2. ``preset`` roles (from the classes of ready-made outlines).
    3. The curation file, object by object.

    Parameters
    ----------
    table
        Object table with ``structure_id``, ``label``, ``area_um2`` and ``flags`` (joined by
        ``;``, empty when none). Changed in place and returned.
    flag_actions
        Action (``keep``, ``censor`` or ``remove``) by flag.
    curation
        Curation of this sample and name, or None.
    preset
        Role by label, or None.

    Returns
    -------
    pandas.DataFrame
        The table with ``decision``, ``role`` and ``curated`` (the curation action, empty
        when none), and ``kept`` equal to ``role == "kept"``.

    Raises
    ------
    CurationError
        When the curation file was made for another segmentation, or names IDs that do not
        exist.
    """
    current = segmentation_id(table)
    role = np.full(len(table), "kept", dtype=object)
    decision = np.full(len(table), "kept", dtype=object)
    for i, text in enumerate(table["flags"].fillna("")):
        role[i], decision[i] = flag_role(text, flag_actions)
    table["decision"] = decision
    if preset:
        for i, label in enumerate(table["label"]):
            if int(label) in preset:
                role[i] = preset[int(label)]
    curated = np.full(len(table), "", dtype=object)
    if curation is not None and curation.actions:
        other = curation.segmentation - {current}
        if other:
            raise CurationError(
                f"curation file {curation.path.name} was made for segmentation "
                f"{', '.join(sorted(other))}, but this run's segmentation is {current} (the "
                "threshold or a segmentation setting changed, so structure IDs changed). "
                "Curate the new template in structures/curation/, or restore the settings."
            )
        index = {sid: i for i, sid in enumerate(table["structure_id"])}
        unknown = sorted(set(curation.actions) - set(index))
        if unknown:
            raise CurationError(
                f"curation file {curation.path.name} names IDs that do not exist: "
                f"{', '.join(unknown[:5])}{' ...' if len(unknown) > 5 else ''}"
            )
        for sid, action in curation.actions.items():
            role[index[sid]] = ACTION_ROLE[action]
            curated[index[sid]] = action
    table["role"] = role
    table["curated"] = curated
    table["kept"] = table["role"] == "kept"
    table.attrs["segmentation"] = current
    return table


def curation_template(table: pd.DataFrame, segmentation: str) -> pd.DataFrame:
    """Build the curation template of one sample and name: every object, empty actions.

    Parameters
    ----------
    table
        Object table with roles (from :func:`assign_roles`).
    segmentation
        The segmentation fingerprint.

    Returns
    -------
    pandas.DataFrame
        ``structure_id``, ``segmentation``, ``role``, ``decision``, ``flags``,
        ``curated``, ``area_um2``, ``centroid_x_um``, ``centroid_y_um`` and ``action``.
        The action is the one applied in this run (so the template can be edited
        further), else empty.
    """
    missing = pd.Series(np.nan, index=table.index)  # ready-made outlines without pixels
    out = pd.DataFrame({
        "structure_id": table["structure_id"], "segmentation": segmentation,
        "role": table["role"], "decision": table["decision"],
        "flags": table.get("flags", pd.Series("", index=table.index)),
        "curated": table["curated"],
        "area_um2": table["area_um2"].round(2),
        "centroid_x_um": table.get("centroid_x_um", missing).round(2),
        "centroid_y_um": table.get("centroid_y_um", missing).round(2),
        "action": table["curated"],
    })  # fmt: skip
    return out


def censoring_on_mask_grid(
    pixels: np.ndarray, seg_pixel_um: float, mask_shape: tuple[int, int], mask_pixel_um: float
) -> np.ndarray:
    """Draw the censoring objects onto the mask grid.

    A mask pixel is set when the center of any segmentation pixel of a censoring object
    lies in it, so the censoring area is never smaller than the objects (the cells'
    censoring is measured to this mask, accurate to a mask pixel).

    Parameters
    ----------
    pixels
        The censoring objects' pixels on the segmentation grid (boolean).
    seg_pixel_um
        Segmentation pixel size in µm.
    mask_shape
        Shape of the mask grid (rows, columns).
    mask_pixel_um
        Mask pixel size in µm.

    Returns
    -------
    numpy.ndarray
        Boolean mask on the mask grid.
    """
    out = np.zeros(mask_shape, bool)
    rows, cols = np.nonzero(pixels)
    # Segmentation pixel centers in µm, then the mask pixel that holds each.
    mrow = np.minimum(((rows + 0.5) * seg_pixel_um / mask_pixel_um).astype(np.int64),
                      mask_shape[0] - 1)  # fmt: skip
    mcol = np.minimum(((cols + 0.5) * seg_pixel_um / mask_pixel_um).astype(np.int64),
                      mask_shape[1] - 1)  # fmt: skip
    out[mrow, mcol] = True
    return out


# ---- Regions as polygons, and the files for editing ---------------------------------------


def mask_polygons(mask: np.ndarray, pixel_um: float) -> object:
    """Outline a boolean mask as (Multi)Polygon in µm, along the pixel edges.

    Runs of set pixels in each row become rectangles, which are merged; exact, and fast
    enough for masks on the 1.7 µm mask grid.

    Parameters
    ----------
    mask
        Boolean mask; pixel (i, j) covers x from j to j + 1 and y from i to i + 1 pixels.
    pixel_um
        Pixel size in µm.

    Returns
    -------
    shapely geometry
        The union of the mask's pixels (an empty Polygon when the mask is empty).
    """
    boxes = []
    for i in np.flatnonzero(mask.any(axis=1)):
        row = np.r_[False, mask[i], False].astype(np.int8)
        change = np.flatnonzero(np.diff(row))
        for start, stop in zip(change[::2], change[1::2], strict=True):
            boxes.append(shapely.box(start, i, stop, i + 1))
    if not boxes:
        return shapely.Polygon()
    union = shapely.union_all(boxes)
    return scale(union, xfact=pixel_um, yfact=pixel_um, origin=(0, 0))


def _annotation(geometry: object, class_name: str, properties: dict) -> dict:
    """Return a GeoJSON feature that QuPath imports as an annotation of a class."""
    return {
        "type": "Feature",
        "geometry": mapping(geometry),
        "properties": {
            "objectType": "annotation",
            "classification": {"name": class_name},
            **properties,
        },
    }


def write_for_editing(path: Path, name: str, kept: dict, censoring: dict, ids: dict,
                 stained: np.ndarray, mask_pixel_um: float,
                 reference_px_um: float) -> Path:  # fmt: skip
    """Write the structures and the stained region of one sample for editing.

    Coordinates are pixels of the reference image (the Xenium morphology image, and a
    structure image placed on its grid): viewers such as QuPath read GeoJSON coordinates as
    pixels of the image they have open. Classes (``properties.classification.name``, as
    QuPath writes them): ``<name>`` for kept structures, ``<name> censoring`` for censoring
    objects, ``stained region`` for the stained region. After editing, export the
    annotations as GeoJSON and give the file as ``polygons`` (and, for the edited region,
    as ``stained_region``) with ``polygon_units: reference_px``.

    Parameters
    ----------
    path
        Output file (``.geojson``).
    name
        Structure name.
    kept, censoring
        Outlines in µm by label, of the kept and the censoring objects.
    ids
        Structure ID by label.
    stained
        The stained region on the mask grid.
    mask_pixel_um
        Mask pixel size in µm.
    reference_px_um
        Pixel size of the reference image in µm.

    Returns
    -------
    Path
        The file written.
    """
    to_px = 1.0 / reference_px_um
    features = []
    for outlines, class_name in ((kept, name), (censoring, censoring_class(name))):
        for label, geometry in outlines.items():
            g = scale(geometry, xfact=to_px, yfact=to_px, origin=(0, 0))
            features.append(_annotation(g, class_name, {"structure_id": ids.get(label)}))
    region = mask_polygons(stained, mask_pixel_um)
    if not region.is_empty:
        g = scale(region, xfact=to_px, yfact=to_px, origin=(0, 0))
        features.append(_annotation(g, STAINED_REGION_CLASS, {}))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def _class_name(properties: dict | None) -> str | None:
    """Return the class of a GeoJSON feature, written as QuPath writes it (or None)."""
    if not properties:
        return None
    value = properties.get("classification")
    if isinstance(value, dict):
        value = value.get("name")
    return value if isinstance(value, str) else None


def read_features(
    path: Path, units: str = "um", reference_px_um: float | None = None
) -> list[tuple[object, str | None]]:
    """Read polygons with their class from a GeoJSON file, in µm of the reference frame.

    Reads a FeatureCollection, a single Feature, a bare geometry, or a list of features (as
    some QuPath versions export). Non-polygonal geometries are skipped.

    Parameters
    ----------
    path
        The GeoJSON file.
    units
        ``um`` (µm of the reference frame) or ``reference_px`` (pixels of the reference
        image, as QuPath exports).
    reference_px_um
        Pixel size of the reference image in µm (needed for ``reference_px``).

    Returns
    -------
    list of (geometry, class name or None)
        In file order.
    """
    from anzu.structure_segmentation import _polygonal

    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        features = data
    elif data.get("type") == "FeatureCollection":
        features = data.get("features", [])
    elif data.get("type") == "Feature":
        features = [data]
    else:
        features = [{"type": "Feature", "geometry": data, "properties": {}}]
    factor = 1.0
    if units == "reference_px":
        if reference_px_um is None:
            raise ValueError("reference_px units need the reference pixel size")
        factor = reference_px_um
    out = []
    for f in features:
        g = f.get("geometry") if isinstance(f, dict) else None
        if g is None:
            continue
        geometry = _polygonal(make_valid(shape(g)))
        if geometry is None:
            continue
        if factor != 1.0:
            geometry = scale(geometry, xfact=factor, yfact=factor, origin=(0, 0))
        out.append((geometry, _class_name(f.get("properties"))))
    return out


def outline_class(features: list[tuple[object, str | None]], name: str) -> str:
    """Find the class that marks the structures in a file of outlines.

    Normally the structure name (or no class at all). Outlines drawn elsewhere often have
    their own class, such as "Amyloid plaque". When nothing in the file has the structure
    name's classes and one other class is left (besides the stained region), that class is
    used. With several, anzu cannot know which is meant.

    Parameters
    ----------
    features
        From :func:`read_features`.
    name
        Structure name.

    Returns
    -------
    str
        The class of the structures: ``name``, or the file's only other class.

    Raises
    ------
    ValueError
        When no outline has the structure name's classes and there are several others.
    """
    classes = {c for _, c in features if c}
    if len(classes) < len({c for _, c in features}) or classes & {name, censoring_class(name)}:
        return name  # outlines without a class, or with this structure's classes
    # "<class> censoring" belongs to "<class>".
    suffix = censoring_class("")
    others = sorted({c.removesuffix(suffix) for c in classes - {STAINED_REGION_CLASS}})
    if not others:
        return name
    if len(others) > 1:
        raise ValueError(
            f"no outline has the class {name!r}; the file has the classes {others}. Rename "
            "the class of the structures, or keep only their outlines"
        )
    return others[0]


def split_outlines(features: list[tuple[object, str | None]],
                   name: str) -> tuple[list, dict[int, str]]:  # fmt: skip
    """Pick the outlines of a structure name from classified features, with preset roles.

    Features of class ``<name>`` or without a class are structures; ``<name> censoring``
    are censoring objects; other classes (the stained region, other structure names) are
    left out. A file with one class of its own uses that class (:func:`outline_class`).

    Parameters
    ----------
    features
        From :func:`read_features`.
    name
        Structure name.

    Returns
    -------
    tuple
        The outlines (labels are their position, from 1) and the preset role by label for
        the censoring ones.

    Raises
    ------
    ValueError
        When the class of the structures is not clear (:func:`outline_class`).
    """
    name = outline_class(features, name)
    outlines, preset = [], {}
    for geometry, class_name in features:
        if class_name in (None, "", name):
            outlines.append(geometry)
        elif class_name == censoring_class(name):
            outlines.append(geometry)
            preset[len(outlines)] = "censoring"
    return outlines, preset


def region_from_features(features: list[tuple[object, str | None]]) -> list:
    """Pick the stained-region polygons among classified features (``stained region``).

    When no feature has that class, every feature counts as stained region (a file drawn
    for the region alone).

    Parameters
    ----------
    features
        From :func:`read_features`.

    Returns
    -------
    list
        Polygons in µm.
    """
    region = [g for g, c in features if c == STAINED_REGION_CLASS]
    return region if region else [g for g, _ in features]


def read_stained_region(path: Path, grid: object, units: str,
                        reference_px_um: float) -> np.ndarray:  # fmt: skip
    """Read a stained region from a file onto the mask grid (``stained_region``).

    Parameters
    ----------
    path
        A GeoJSON file (polygons; those of class ``stained region`` when the file has
        classes) or a binary mask TIFF on the reference grid.
    grid
        The mask grid (:class:`anzu.structures.MaskGrid`).
    units
        Units of GeoJSON coordinates: ``um`` or ``reference_px``.
    reference_px_um
        Pixel size of the reference image in µm.

    Returns
    -------
    numpy.ndarray
        Boolean mask on the mask grid: a pixel is in the region when its center is.
    """
    from anzu.structure_segmentation import rasterize_polygons, read_label_mask

    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        labels, _ = read_label_mask(path, grid)
        return labels > 0
    polygons = region_from_features(read_features(path, units, reference_px_um))
    labels, _ = rasterize_polygons(polygons, grid)
    return labels > 0


def add_censoring(masks: object, objects: object) -> None:
    """Add the censoring structures to the masks, so they censor like unstained tissue.

    Sets ``masks.censoring_structures``, adds it to ``masks.censor`` (what the cells'
    censoring and the density's area use) and records its area in the summary as
    ``censoring_structures_mm2``. ``censor_mm2`` stays the unstained tissue that censors.

    Parameters
    ----------
    masks
        The :class:`anzu.structures.StructureMasks`; changed in place.
    objects
        The :class:`anzu.structure_segmentation.StructureObjects` of the same sample and name.
    """
    if objects.censoring_pixels is None:
        extra = np.zeros(masks.grid.shape, bool)
    else:
        extra = censoring_on_mask_grid(objects.censoring_pixels, objects.grid.pixel_um,
                                       masks.grid.shape, masks.grid.pixel_um)  # fmt: skip
    masks.censoring_structures = extra
    masks.censor = masks.censor | extra
    masks.summary["censoring_structures_mm2"] = float(extra.sum() * masks.grid.pixel_area_mm2)
