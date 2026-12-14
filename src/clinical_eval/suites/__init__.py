"""Evaluation suites: a list of items plus a way to score an answer."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from clinical_eval.types import Item


class Suite(Protocol):
    name: str
    items: list[Item]

    def score(self, item: Item, output: str) -> tuple[float, dict[str, bool]]: ...


def make_suite(spec: dict, base_dir: Path) -> Suite:
    kind = spec.get("kind")
    if kind == "mcqa":
        from clinical_eval.suites.mcqa import MCQASuite

        return MCQASuite.from_jsonl(
            name=spec.get("name", "mcqa"),
            path=base_dir / spec["path"],
            limit=spec.get("limit"),
            style=spec.get("style", "letter"),
        )
    raise ValueError(f"unknown suite kind: {kind!r} (expected 'mcqa')")
