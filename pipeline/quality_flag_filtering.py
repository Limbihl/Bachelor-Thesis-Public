from __future__ import annotations

from collections.abc import Iterable

"""
Shared helpers for filtering fit results by explicit quality-flag names.

Adjustable flag lists belong in the run, plot, or analysis settings. This
module only contains the reusable parsing and filtering checks.
"""


def parse_quality_flags(value: object) -> set[str]:
    """Parse the semicolon-separated quality_flags CSV field into a set."""
    if value is None:
        return set()

    text = str(value)
    if not text.strip() or text.lower() == "nan":
        return set()

    return {flag.strip() for flag in text.split(";") if flag.strip()}


def has_excluded_quality_flag(
    quality_flags: Iterable[str],
    excluded_quality_flags: Iterable[str],
    exclude_all_quality_flags: bool = False,
) -> bool:
    """Return True for any flag when exclude_all=True, otherwise for overlap."""
    flag_names = set(quality_flags)
    if exclude_all_quality_flags:
        return bool(flag_names)
    return bool(flag_names & set(excluded_quality_flags))


def row_has_excluded_quality_flag(
    value: object,
    excluded_quality_flags: Iterable[str],
    exclude_all_quality_flags: bool = False,
) -> bool:
    """Check a semicolon-separated quality_flags CSV value against exclusions."""
    return has_excluded_quality_flag(
        parse_quality_flags(value),
        excluded_quality_flags,
        exclude_all_quality_flags=exclude_all_quality_flags,
    )
