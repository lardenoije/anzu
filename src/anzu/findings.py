"""Findings: the pass, warn and fail messages that every check produces.

Checks never drop data on their own. They report findings; the report shows them with the
threshold that was used, and the user decides through the configuration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

#: Severity levels, mildest first.
Level = Literal["info", "pass", "warn", "fail"]
LEVELS: tuple[str, ...] = ("info", "pass", "warn", "fail")


@dataclass(frozen=True)
class Finding:
    """One result of a check.

    Parameters
    ----------
    level
        ``info`` (for the record), ``pass``, ``warn`` (look at this) or ``fail`` (results
        would be wrong; fix the input or the configuration).
    check
        Short name of the check, for example ``"placement"``.
    message
        What was found, in plain language, with numbers and thresholds.
    sample
        Sample ID, or None for findings about the whole run.
    """

    level: Level
    check: str
    message: str
    sample: str | None = None

    def to_dict(self) -> dict:
        """Return the finding as a plain dictionary (for JSON files)."""
        return asdict(self)


def worst_level(findings: list[Finding]) -> str:
    """Return the most severe level among findings.

    Parameters
    ----------
    findings
        Findings to summarize.

    Returns
    -------
    str
        ``"fail"``, ``"warn"``, ``"pass"`` or ``"info"`` (``"pass"`` if there are none).
    """
    if not findings:
        return "pass"
    return max((f.level for f in findings), key=LEVELS.index)
