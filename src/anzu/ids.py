"""Cell identity: the cell key contract.

Every cell is identified by its sample and the platform's own cell ID, joined into one key:

    cell_key = "<sample_id>:<cell_id>"

The platform's ID is kept exactly as the platform wrote it (no stripped suffixes, no added
positional suffixes), because cell IDs repeat across samples and runs: two Xenium runs
can both contain a cell "aaaabbbb-1". Sample IDs may not contain ":", so splitting a key at
its first ":" always recovers both parts, even if a platform's cell IDs contain ":".
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

#: Allowed sample IDs: letters, digits, dots, dashes, underscores; starting with a letter or
#: digit. Excludes ":" (the key separator) and whitespace.
SAMPLE_ID_PATTERN: str = r"[A-Za-z0-9][A-Za-z0-9._-]*"

#: Separator between sample ID and cell ID in a cell key.
KEY_SEPARATOR: str = ":"


def validate_sample_id(sample_id: str) -> str:
    """Check that a sample ID can be used in cell keys.

    Parameters
    ----------
    sample_id
        The sample ID.

    Returns
    -------
    str
        The same sample ID.

    Raises
    ------
    ValueError
        If the ID contains characters other than letters, digits, '.', '-' and '_'.
    """
    if not re.fullmatch(SAMPLE_ID_PATTERN, sample_id):
        raise ValueError(f"invalid sample id {sample_id!r}")
    return sample_id


def make_cell_keys(sample_id: str, cell_ids: Iterable[str]) -> np.ndarray:
    """Build cell keys for the cells of one sample.

    Parameters
    ----------
    sample_id
        The sample ID (validated).
    cell_ids
        The platform's cell IDs, unchanged.

    Returns
    -------
    numpy.ndarray
        Array of strings ``"<sample_id>:<cell_id>"``, in the input order.
    """
    validate_sample_id(sample_id)
    ids = np.asarray(list(cell_ids) if not isinstance(cell_ids, np.ndarray) else cell_ids)
    return np.char.add(f"{sample_id}{KEY_SEPARATOR}", ids.astype(str))


def split_cell_key(cell_key: str) -> tuple[str, str]:
    """Split a cell key into sample ID and cell ID.

    Parameters
    ----------
    cell_key
        A key built by :func:`make_cell_keys`.

    Returns
    -------
    tuple of str
        (sample_id, cell_id).
    """
    sample_id, sep, cell_id = cell_key.partition(KEY_SEPARATOR)
    if not sep:
        raise ValueError(f"{cell_key!r} is not a cell key (no {KEY_SEPARATOR!r})")
    return sample_id, cell_id


def duplicated_ids(cell_ids: Iterable[str]) -> list[str]:
    """List cell IDs that occur more than once within one sample.

    Parameters
    ----------
    cell_ids
        The cell IDs of one sample.

    Returns
    -------
    list of str
        Each duplicated ID once, sorted.
    """
    series = pd.Series(list(cell_ids), dtype=str)
    return sorted(series[series.duplicated()].unique())
