"""Protein image: metadata, channel names and lazy pixel access.

Whole-slide protein images can be tens of gigabytes, so this module never reads pixels when
it only needs metadata, and gives pixel access through lazy arrays (dask on top of
tifffile's zarr view) that load only the tiles a computation touches. Reading tiles is fast
only if the file itself is stored in tiles; :func:`inspect_protein_image` reports this.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import tifffile
import zarr

from anzu.config import ChannelsConfig

#: Conversion of OME length units to micrometers.
_UNIT_TO_UM: dict[str, float] = {
    "µm": 1.0, "um": 1.0, "micron": 1.0, "nm": 1e-3, "Å": 1e-4, "mm": 1e3, "cm": 1e4, "m": 1e6,
}  # fmt: skip


@dataclass
class ProteinImageInfo:
    """Metadata of a protein image, read without loading pixels.

    Parameters
    ----------
    path
        The image file.
    raw_channel_names
        Channel names as found in the metadata (or the channel CSV).
    channel_names
        Names after cleaning and renaming, in file order.
    excluded
        Names (after cleaning and renaming) that the configuration excludes.
    dtype
        Pixel data type, for example ``uint8`` or ``uint16``.
    shape
        (channels, height, width) of the full-resolution level.
    level_shapes
        (height, width) of every pyramid level, full resolution first.
    pixel_size_um
        Pixel size in µm (x and y equal), or None if unknown.
    pixel_size_source
        Where the pixel size came from: ``"metadata"``, ``"config"`` or ``None``.
    is_ome
        True for OME-TIFF files.
    is_tiled
        True if the full-resolution level is stored in tiles.
    tile_shape
        (height, width) of a tile, or None.
    compression
        Compression name, for example ``"ZLIB"`` or ``"NONE"``.
    warnings
        Problems found while reading the metadata.
    xenium_protein_channels
        Names (after cleaning and renaming) of the channels that are Xenium Protein images:
        background-subtracted by 10x with an offset of 100, and 0 where 10x could not
        correct the pixel. Set by the inspect step (:func:`anzu.inputs.inspect_sample`);
        empty for other images.
    """

    path: Path
    raw_channel_names: list[str]
    channel_names: list[str]
    excluded: list[str]
    dtype: str
    shape: tuple[int, int, int]
    level_shapes: list[tuple[int, int]]
    pixel_size_um: float | None
    pixel_size_source: str | None
    is_ome: bool
    is_tiled: bool
    tile_shape: tuple[int, int] | None
    compression: str
    warnings: list[str] = field(default_factory=list)
    xenium_protein_channels: list[str] = field(default_factory=list)

    @property
    def bit_depth(self) -> int:
        """Bits per pixel value (8 for uint8, 16 for uint16)."""
        return np.dtype(self.dtype).itemsize * 8

    @property
    def n_channels(self) -> int:
        """Number of channels."""
        return self.shape[0]

    @property
    def size_gb(self) -> float:
        """Uncompressed size of the full-resolution level, in gigabytes."""
        return float(np.prod(self.shape) * np.dtype(self.dtype).itemsize / 1e9)


def strip_patterns(raw: list[str], patterns: list[str]) -> list[str]:
    """Remove each regular expression from every name, then strip whitespace.

    Parameters
    ----------
    raw
        Channel names.
    patterns
        Regular expressions to remove, applied in order.

    Returns
    -------
    list of str
        Cleaned names (before renaming).
    """
    cleaned = []
    for name in raw:
        for pattern in patterns:
            name = re.sub(pattern, "", name)
        cleaned.append(name.strip())
    return cleaned


def clean_channel_names(raw: list[str], settings: ChannelsConfig) -> list[str]:
    """Clean and rename channel names.

    Each cleaning pattern is removed from every name (in order), surrounding whitespace is
    stripped, and then the rename map is applied.

    Parameters
    ----------
    raw
        Channel names from the image metadata.
    settings
        The configuration's channel settings.

    Returns
    -------
    list of str
        Cleaned names, in the same order.

    Raises
    ------
    ValueError
        If two channels end up with the same name, or a name ends up empty.
    """
    cleaned = [settings.rename.get(n, n) for n in strip_patterns(raw, settings.clean_patterns)]
    if any(not name for name in cleaned):
        raise ValueError(f"a channel name is empty after cleaning: {raw}")
    duplicates = sorted({n for n in cleaned if cleaned.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"channel names are not unique after cleaning and renaming: {duplicates}. "
            "Adjust channels.clean_patterns or channels.rename."
        )
    return cleaned


def _as_list(value: object) -> list:
    """Wrap a single dict from tifffile's XML parser in a list.

    Parameters
    ----------
    value
        A list, a single item or None.

    Returns
    -------
    list
        The items as a list.
    """
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _ome_pixels(tif: tifffile.TiffFile) -> dict | None:
    """Return the OME ``Pixels`` element of the first image, as a dictionary.

    Parameters
    ----------
    tif
        Open TIFF file.

    Returns
    -------
    dict or None
        The parsed element, or None if the file has no OME metadata.
    """
    if not tif.is_ome or not tif.ome_metadata:
        return None
    ome = tifffile.xml2dict(tif.ome_metadata).get("OME", {})
    images = _as_list(ome.get("Image"))
    return images[0].get("Pixels") if images else None


def _pixel_size_from_ome(pixels: dict | None) -> tuple[float | None, list[str]]:
    """Read the physical pixel size from OME metadata.

    Parameters
    ----------
    pixels
        OME ``Pixels`` element.

    Returns
    -------
    tuple
        (pixel size in µm or None, warnings).
    """
    if not pixels or "PhysicalSizeX" not in pixels:
        return None, []
    warnings = []
    sizes = []
    for axis in ("X", "Y"):
        value = pixels.get(f"PhysicalSize{axis}")
        if value is None:
            continue
        unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")  # µm is the OME default
        if unit not in _UNIT_TO_UM:
            warnings.append(f"unknown pixel size unit {unit!r}; pixel size ignored")
            return None, warnings
        sizes.append(float(value) * _UNIT_TO_UM[unit])
    if len(sizes) == 2 and not np.isclose(sizes[0], sizes[1], rtol=1e-3):
        warnings.append(
            f"pixels are not square ({sizes[0]:.5f} × {sizes[1]:.5f} µm); anzu uses the x size"
        )
    return sizes[0], warnings


def _channel_axis(axes: str, shape: tuple[int, ...]) -> tuple[str, tuple[int, ...]]:
    """Identify the channel axis of an image series.

    Axes of length 1 other than Y and X are dropped. What remains must be Y, X and at most
    one other axis, which is treated as channels (tifffile names it C, I, Q or S).

    Parameters
    ----------
    axes
        tifffile axes string, for example ``"CYX"`` or ``"TCZYX"``.
    shape
        Shape of the series.

    Returns
    -------
    tuple
        (axes without singleton axes, their shape).

    Raises
    ------
    ValueError
        If the image has more than one non-spatial axis of length > 1.
    """
    kept = [(a, s) for a, s in zip(axes, shape, strict=True) if s > 1 or a in "YX"]
    others = [a for a, _ in kept if a not in "YX"]
    if len(others) > 1:
        raise ValueError(f"image has axes {axes} with shape {shape}; expected channels, Y and X")
    return "".join(a for a, _ in kept), tuple(s for _, s in kept)


def inspect_protein_image(
    path: Path,
    settings: ChannelsConfig,
    channel_csv: Path | None = None,
    pixel_size_override_um: float | None = None,
    warn_unmatched: bool = True,
) -> ProteinImageInfo:
    """Read a protein image's metadata without loading pixels.

    Parameters
    ----------
    path
        Image file (OME-TIFF preferred; any TIFF with a channel CSV works).
    settings
        Channel cleaning, renaming and exclusion settings.
    channel_csv
        Optional CSV with columns ``index`` and ``name``; overrides metadata names.
    pixel_size_override_um
        Pixel size from the configuration, for images without one in their metadata.
    warn_unmatched
        Warn about excluded or renamed channels that the image does not have. Off for
        structure images: those settings are written for the protein image's channels.

    Returns
    -------
    ProteinImageInfo
        The metadata and any warnings.

    Raises
    ------
    FileNotFoundError
        If the image does not exist.
    ValueError
        If the channel names cannot be determined or are not unique.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"protein image not found: {path}")
    warnings: list[str] = []
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes, shape = _channel_axis(series.axes, series.shape)
        if axes == "YX":
            axes, shape = "CYX", (1, *shape)
        if axes[-2:] != "YX":
            raise ValueError(f"expected the last two axes to be Y and X, found {series.axes}")
        page = series.keyframe  # the first page of the full-resolution level
        level_shapes = []
        for level in series.levels:
            _, level_shape = _channel_axis(level.axes, level.shape)
            level_shapes.append(tuple(level_shape[-2:]))
        pixels = _ome_pixels(tif)
        raw_names = [c.get("Name", "") for c in _as_list((pixels or {}).get("Channel"))]
        pixel_size, size_warnings = _pixel_size_from_ome(pixels)
        warnings += size_warnings
        info = {
            "dtype": str(series.dtype),
            "is_ome": bool(tif.is_ome),
            "is_tiled": bool(page.is_tiled),
            "tile_shape": (page.tilelength, page.tilewidth) if page.is_tiled else None,
            "compression": page.compression.name,
        }

    # Channel names: the CSV wins over the metadata.
    if channel_csv is not None:
        table = pd.read_csv(channel_csv)
        if not {"index", "name"} <= set(table.columns):
            raise ValueError(f"{channel_csv}: needs columns 'index' and 'name'")
        raw_names = list(table.sort_values("index")["name"].astype(str))
    if len(raw_names) != shape[0] or not all(raw_names):
        raise ValueError(
            f"{path.name}: found {len(raw_names)} channel names for {shape[0]} channels. "
            "Provide a channel CSV (protein.channel_names) with columns index and name."
        )
    names = clean_channel_names(raw_names, settings)

    # Pixel size: metadata first; the configuration only fills a gap or is checked.
    source = "metadata" if pixel_size is not None else None
    if pixel_size_override_um is not None:
        if pixel_size is not None and not np.isclose(pixel_size, pixel_size_override_um, rtol=1e-3):
            warnings.append(
                f"configured pixel size {pixel_size_override_um} µm differs from the image "
                f"metadata ({pixel_size:.5f} µm); using the configured value"
            )
        pixel_size, source = pixel_size_override_um, "config"

    excluded = [n for n in names if n in settings.exclude]
    unknown = [n for n in settings.exclude if n not in names]
    if unknown and warn_unmatched:
        warnings.append(f"channels to exclude not found in the image: {unknown}")
    before_rename = strip_patterns(raw_names, settings.clean_patterns)
    unused_renames = [old for old in settings.rename if old not in before_rename]
    if unused_renames and warn_unmatched:
        warnings.append(f"rename entries that match no channel: {unused_renames}")
    if info["dtype"] == "uint8":
        warnings.append(
            "8-bit image: bright channels saturate at 255 and dim channels lose resolution"
        )
    if not info["is_tiled"]:
        warnings.append(
            "the image is not stored in tiles, so reading parts of it is slow; consider "
            "converting it once to a tiled pyramidal OME-TIFF"
        )
    if len(level_shapes) == 1 and min(shape[1:]) > 4096:
        warnings.append("the image has no lower-resolution levels (pyramid); overviews are slow")

    return ProteinImageInfo(
        path=path,
        raw_channel_names=raw_names,
        channel_names=names,
        excluded=excluded,
        shape=tuple(int(s) for s in shape),
        level_shapes=[tuple(int(v) for v in s) for s in level_shapes],
        pixel_size_um=pixel_size,
        pixel_size_source=source,
        warnings=warnings,
        **info,
    )


def open_level(path: Path, level: int = 0) -> da.Array:
    """Open one pyramid level of an image as a lazy (channels, height, width) array.

    Nothing is read until the array (or a slice of it) is computed, and then only the tiles
    that the slice touches.

    Parameters
    ----------
    path
        Image file.
    level
        Pyramid level; 0 is full resolution.

    Returns
    -------
    dask.array.Array
        Lazy array of shape (channels, height, width).
    """
    store = tifffile.imread(path, aszarr=True, series=0, level=level)
    array = da.from_zarr(zarr.open_array(store, mode="r"))
    with tifffile.TiffFile(path) as tif:
        axes = tif.series[0].levels[level].axes
    shape = array.shape
    kept_axes, _ = _channel_axis(axes, shape)
    # Drop singleton axes that are not Y or X, then add a channel axis if there is none.
    index = tuple(
        0 if (s == 1 and a not in "YX") else slice(None) for a, s in zip(axes, shape, strict=True)
    )
    array = array[index]
    if kept_axes == "YX":
        array = array[None]
    return array
