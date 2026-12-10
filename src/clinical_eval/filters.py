"""Topic exclusion for public datasets.

Drop items that mention any excluded term (whole word, case-insensitive) and keep a
count of what was removed, so the report can say how much of the dataset was filtered
and why. The term list comes from config; nothing is excluded by default.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from clinical_eval.types import Item


@dataclass
class FilterReport:
    kept: int = 0
    removed: int = 0
    by_term: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {"kept": self.kept, "removed": self.removed, "by_term": dict(self.by_term)}


def _pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(term)}", re.IGNORECASE)


def exclude_topics(items: Iterable[Item], terms: list[str]) -> tuple[list[Item], FilterReport]:
    patterns = [(t, _pattern(t)) for t in terms]
    report = FilterReport()
    kept: list[Item] = []
    for item in items:
        text = " ".join([item.prompt, str(item.meta.get("question", ""))])
        hit = next((t for t, p in patterns if p.search(text)), None)
        if hit is None:
            kept.append(item)
        else:
            report.by_term[hit] += 1
    report.kept, report.removed = len(kept), sum(report.by_term.values())
    return kept, report
