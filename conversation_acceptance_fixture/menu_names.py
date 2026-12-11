"""Return available cafe menu names in case-insensitive alphabetical order."""

from abc import ABC, abstractmethod
from collections.abc import Iterable


class NameOrdering(ABC):
    @abstractmethod
    def apply(self, names: Iterable[str]) -> list[str]:
        raise NotImplementedError


class AlphabeticalOrdering(NameOrdering):
    def apply(self, names: Iterable[str]) -> list[str]:
        return sorted(names, key=str.casefold)


class NameOrderingRegistry:
    def __init__(self) -> None:
        self._strategies: dict[str, NameOrdering] = {}

    def register(self, name: str, strategy: NameOrdering) -> None:
        self._strategies[name] = strategy

    def order(self, name: str, names: Iterable[str]) -> list[str]:
        return self._strategies[name].apply(names)


def available_names(rows: Iterable[tuple[str, bool]]) -> list[str]:
    methods = NameOrderingRegistry()
    methods.register("alphabetical", AlphabeticalOrdering())
    return methods.order("alphabetical", (name for name, available in rows if available))
