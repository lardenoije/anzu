"""Tiled reading of pyramidal images, for both the reference (Xenium) and protein images.

A :class:`TiledImage` reads rectangular regions of one channel at one pyramid level,
loading only the stored tiles that the region touches. It works on any TIFF that tifffile
can open, and is safe to use from several threads (each thread opens its own handle).

Region coordinates are pixel indices of the chosen level: rows ``y0:y1``, columns ``x0:x1``,
like numpy slicing.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import tifffile
import zarr


class TiledImage:
    """Lazy, tiled access to a (multichannel) pyramidal image.

    Parameters
    ----------
    path
        Image file.
    channel_names
        Names of the channels in file order (for :meth:`channel_index`), or None.
    only_channel
        Show one channel of a multichannel file as if it were a one-channel image: every
        read returns this channel, whatever channel is asked for. Used for the nuclear
        channel of a protein image that is also the reference frame, so that code written for
        a one-channel DAPI image works on it unchanged.
    """

    def __init__(self, path: Path, channel_names: list[str] | None = None,
                 only_channel: int | None = None) -> None:  # fmt: skip
        self.path = Path(path)
        self.channel_names = channel_names
        self.only_channel = only_channel
        with tifffile.TiffFile(self.path) as tif:
            series = tif.series[0]
            self.levels = [(lvl.axes, tuple(lvl.shape)) for lvl in series.levels]
            self.dtype = np.dtype(series.dtype)
        self._local = threading.local()

    def __getstate__(self) -> dict:
        """Drop open file handles when the object is sent to another process."""
        state = self.__dict__.copy()
        state.pop("_local", None)
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore after transfer to another process (handles reopen on first read)."""
        self.__dict__.update(state)
        self._local = threading.local()

    @property
    def n_levels(self) -> int:
        """Number of pyramid levels."""
        return len(self.levels)

    def level_shape(self, level: int = 0) -> tuple[int, int]:
        """(height, width) of a level, in pixels.

        Parameters
        ----------
        level
            Pyramid level (0 is full resolution).

        Returns
        -------
        tuple of int
            Height and width.
        """
        axes, shape = self.levels[level]
        return shape[axes.index("Y")], shape[axes.index("X")]

    def downsample(self, level: int) -> tuple[float, float]:
        """Size of one pixel of a level in level-0 pixels, as (y, x).

        Parameters
        ----------
        level
            Pyramid level.

        Returns
        -------
        tuple of float
            For example (2.0, 2.0) for a level at half resolution.
        """
        h0, w0 = self.level_shape(0)
        h, w = self.level_shape(level)
        return h0 / h, w0 / w

    def channel_index(self, name: str) -> int:
        """Position of a channel by name.

        Parameters
        ----------
        name
            Channel name (as cleaned by anzu).

        Returns
        -------
        int
            Channel index.
        """
        if self.channel_names is None or name not in self.channel_names:
            raise KeyError(f"channel {name!r} not found in {self.path.name}")
        return self.channel_names.index(name)

    def _array(self, level: int) -> zarr.Array:
        """Return the zarr view of a level, opened once per thread.

        Parameters
        ----------
        level
            Pyramid level.

        Returns
        -------
        zarr.Array
            Array with the level's axes.
        """
        arrays = getattr(self._local, "arrays", None)
        if arrays is None:
            arrays = self._local.arrays = {}
        if level not in arrays:
            store = tifffile.imread(self.path, aszarr=True, series=0, level=level)
            arrays[level] = zarr.open_array(store, mode="r")
        return arrays[level]

    def read(
        self, y0: int, y1: int, x0: int, x1: int, channel: int = 0, level: int = 0
    ) -> np.ndarray:
        """Read one channel of a rectangular region.

        Parameters
        ----------
        y0, y1, x0, x1
            Region in pixels of the level (end exclusive). Parts outside the image are
            filled with zeros.
        channel
            Channel index (ignored for single-channel images).
        level
            Pyramid level.

        Returns
        -------
        numpy.ndarray
            2D array of shape (y1 - y0, x1 - x0) in the image's data type.
        """
        if self.only_channel is not None:
            channel = self.only_channel
        axes, shape = self.levels[level]
        h, w = self.level_shape(level)
        out = np.zeros((y1 - y0, x1 - x0), dtype=self.dtype)
        cy0, cy1, cx0, cx1 = max(y0, 0), min(y1, h), max(x0, 0), min(x1, w)
        if cy0 >= cy1 or cx0 >= cx1:
            return out
        index = []
        for axis, size in zip(axes, shape, strict=True):
            if axis == "Y":
                index.append(slice(cy0, cy1))
            elif axis == "X":
                index.append(slice(cx0, cx1))
            elif size > 1:
                index.append(channel)  # the channel axis (C, I, Q or S)
            else:
                index.append(0)
        out[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = self._array(level)[tuple(index)]
        return out

    def read_level(self, level: int, channel: int = 0) -> np.ndarray:
        """Read a whole level of one channel (only sensible for low-resolution levels).

        Parameters
        ----------
        level
            Pyramid level.
        channel
            Channel index.

        Returns
        -------
        numpy.ndarray
            2D array of the level.
        """
        h, w = self.level_shape(level)
        return self.read(0, h, 0, w, channel=channel, level=level)

    def overview_level(self, max_side_px: int = 2048) -> int:
        """Pick the highest-resolution level whose longer side is at most ``max_side_px``.

        Parameters
        ----------
        max_side_px
            Largest allowed side length in pixels.

        Returns
        -------
        int
            Level index (the lowest-resolution level if none is small enough).
        """
        for level in range(self.n_levels):
            if max(self.level_shape(level)) <= max_side_px:
                return level
        return self.n_levels - 1
