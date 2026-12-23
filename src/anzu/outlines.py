"""Cell and nucleus outlines of every sample, in one GeoParquet table.

``anzu qc`` writes ``tables/boundaries.parquet``: one row per outline, with ``cell_key``,
``sample_id``, ``cell_id``, ``kind`` (``"cell"`` or ``"nucleus"``), ``degenerate`` and the
polygon in ``geometry``. Coordinates are in µm in the reference frame (origin top-left, x
right, y down), as in the Xenium output. Degenerate outlines (fewer than three distinct
vertices, or no area) are kept as empty polygons with ``degenerate`` set, so the table has
the same cells as the QC. A cell can have more than one nucleus outline.

GeoParquet is Parquet with the geometry stored as well-known binary (WKB) and a small
metadata block. It opens with ``geopandas.read_parquet`` in Python and with
``sf::st_read`` or ``sfarrow::st_read_parquet`` in R.

Samples are written one at a time, so the outlines of all samples are never in memory
together.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from anzu.ids import make_cell_keys

#: Columns of the outlines table, in order (``geometry`` last).
OUTLINE_COLUMNS: tuple[str, ...] = (
    "cell_key", "sample_id", "cell_id", "kind", "degenerate", "geometry",
)  # fmt: skip


def outline_table(
    sample_id: str, cells: gpd.GeoDataFrame, nuclei: gpd.GeoDataFrame | None
) -> gpd.GeoDataFrame:
    """Combine one sample's cell and nucleus outlines into the outlines table layout.

    Parameters
    ----------
    sample_id
        Sample ID, for the cell keys.
    cells
        Cell outlines from :func:`anzu.io.xenium.read_boundaries` (µm).
    nuclei
        Nucleus outlines from the same reader, or None when the sample has none.

    Returns
    -------
    geopandas.GeoDataFrame
        One row per outline, columns :data:`OUTLINE_COLUMNS`, cell outlines first.
    """
    parts = []
    for kind, frame in (("cell", cells), ("nucleus", nuclei)):
        if frame is None or frame.empty:
            continue
        ids = frame["cell_id"].astype(str).to_numpy()
        parts.append(
            gpd.GeoDataFrame(
                {
                    "cell_key": make_cell_keys(sample_id, ids),
                    "sample_id": sample_id,
                    "cell_id": ids,
                    "kind": kind,
                    "degenerate": frame["degenerate"].to_numpy(bool),
                },
                geometry=frame.geometry.to_numpy(),
            )
        )
    table = pd.concat(parts, ignore_index=True)
    return gpd.GeoDataFrame(table, geometry="geometry")[list(OUTLINE_COLUMNS)]


class OutlineWriter:
    """Write the outlines table one sample at a time.

    Call :meth:`add` per sample and :meth:`close` at the end, or use it as a context
    manager. The file is written under a temporary name (``.partial``) and moved into place
    by :meth:`close`, so a failed run never leaves a half-written table under the real name;
    a leftover ``.partial`` file is overwritten by the next run.

    Parameters
    ----------
    path
        Output file, normally ``tables/boundaries.parquet``.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._partial = self.path.with_suffix(".parquet.partial")
        self._writer: pq.ParquetWriter | None = None
        self.n_rows = 0

    def __enter__(self) -> OutlineWriter:
        return self

    def add(self, table: gpd.GeoDataFrame) -> None:
        """Append one sample's outlines.

        Parameters
        ----------
        table
            Output of :func:`outline_table`.
        """
        import shapely

        columns = [c for c in OUTLINE_COLUMNS if c != "geometry"]
        arrow = pa.Table.from_pandas(pd.DataFrame(table[columns]), preserve_index=False)
        wkb = shapely.to_wkb(table.geometry.to_numpy())
        arrow = arrow.append_column("geometry", pa.array(wkb, type=pa.binary()))
        if self._writer is None:
            # GeoParquet metadata (version 1.0.0). The coordinates are µm of the tissue, not
            # a geographic system, so the coordinate reference system (CRS) is null.
            geo = {"version": "1.0.0", "primary_column": "geometry",
                   "columns": {"geometry": {"encoding": "WKB", "geometry_types": ["Polygon"],
                                            "crs": None}}}  # fmt: skip
            self._schema = arrow.schema.with_metadata({b"geo": json.dumps(geo).encode()})
            self._writer = pq.ParquetWriter(self._partial, self._schema, compression="zstd")
        self._writer.write_table(arrow.cast(self._schema))
        self.n_rows += len(table)

    def close(self) -> None:
        """Finish the file and move it into place (nothing happens if no sample was added)."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            self._partial.replace(self.path)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.close()
        else:
            if self._writer is not None:
                self._writer.close()
            self._partial.unlink(missing_ok=True)


def read_outlines(
    path: Path, sample_id: str | None = None, kind: str | None = None
) -> gpd.GeoDataFrame:
    """Read outlines from ``tables/boundaries.parquet``, optionally for one sample or kind.

    Only the requested rows are read (Parquet row filters), so reading one sample of a
    large project stays fast.

    Parameters
    ----------
    path
        The outlines table.
    sample_id
        Read only this sample.
    kind
        ``"cell"`` or ``"nucleus"``; read only that kind.

    Returns
    -------
    geopandas.GeoDataFrame
        Columns :data:`OUTLINE_COLUMNS`, geometry in µm.
    """
    filters = []
    if sample_id is not None:
        filters.append(("sample_id", "==", sample_id))
    if kind is not None:
        filters.append(("kind", "==", kind))
    return gpd.read_parquet(path, filters=filters or None)
