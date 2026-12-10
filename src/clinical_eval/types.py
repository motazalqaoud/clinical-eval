"""Core data types shared by suites, systems and the runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Item:
    """One evaluation item. ``meta`` carries whatever the suite needs to score it."""

    id: str
    prompt: str
    reference: str = ""
    category: str = "default"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ItemResult:
    item_id: str
    category: str
    seed: int
    score: float  # in [0, 1]
    output: str = ""
    checks: dict[str, bool] = field(default_factory=dict)
    latency_ms: float = 0.0
