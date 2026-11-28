"""Common interface for every architecture-search strategy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from nas_credit.models.spec import MLPSpec


@dataclass(frozen=True)
class SearchResult:
    """Best architecture found by a searcher plus its search history."""

    method: str
    best_spec: MLPSpec
    best_val_score: float
    n_trials: int
    search_seconds: float
    history: list[dict[str, Any]] = field(default_factory=list)


class ArchitectureSearcher(ABC):
    """Strategy interface: consume train/val data, emit a :class:`SearchResult`.

    Implementations must never touch the test split.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable method name used in result tables."""

    @abstractmethod
    def search(self) -> SearchResult:
        """Run the search within the configured budget."""
