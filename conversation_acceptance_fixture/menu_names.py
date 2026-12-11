"""Return available cafe menu names in case-insensitive alphabetical order."""

from collections.abc import Iterable


def available_names(rows: Iterable[tuple[str, bool]]) -> list[str]:
    return sorted((name for name, available in rows if available), key=str.casefold)
