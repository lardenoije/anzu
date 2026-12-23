"""Ordering of cluster labels.

Cluster labels are strings. Leiden clusters are numbers ("0", "1", ..., "12"), and
anchored refinement adds a subcluster part after a dot ("3.0", "3.1" or "3.CD68+").
Sorting them as plain strings puts "10" before "2", and sorting them as integers fails on
"3.0", so every table and figure sorts them with :func:`cluster_sort_key`.
"""

from __future__ import annotations


def cluster_sort_key(label: str) -> tuple:
    """Sort key for a cluster label: the number first, then the subcluster part.

    Parameters
    ----------
    label
        "3", "3.1", "3.CD68+", or any other string (for example a cell type name).

    Returns
    -------
    tuple
        Numbered labels come first, in numeric order; an unsplit cluster comes before its
        subclusters, numbered subclusters before named ones. Labels that do not start
        with a number come last, in alphabetical order.
    """
    head, _, tail = str(label).partition(".")
    if not head.isdigit():
        return (1, 0, False, (1, 0, str(label)))
    sub = (0, int(tail), "") if tail.isdigit() else (1, 0, tail)
    return (0, int(head), tail != "", sub)
