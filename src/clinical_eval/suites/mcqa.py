"""Multiple-choice medical QA from a JSONL file.

One item per line::

    {"id": "q1", "question": "...", "options": {"A": "...", "B": "..."}, "answer": "B",
     "category": "pharmacology"}

The prompt asks for a single letter; scoring takes the first standalone option letter
in the answer (so "B", "(B)", "Answer: B." all count) and compares it with the key.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from clinical_eval.types import Item

PROMPT = (
    "Answer the multiple-choice question. Reply with the letter of the single best "
    "option and nothing else.\n\nQuestion: {question}\n\n{options}\n\nAnswer:"
)


def format_prompt(question: str, options: dict[str, str]) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    return PROMPT.format(question=question, options=opts)


def extract_choice(output: str, letters: list[str]) -> str | None:
    allowed = "".join(sorted(letters))
    match = re.search(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", output.strip())
    return match.group(1) if match else None


@dataclass
class MCQASuite:
    name: str
    items: list[Item]

    @classmethod
    def from_jsonl(cls, name: str, path: Path, limit: int | None = None) -> MCQASuite:
        items: list[Item] = []
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                items.append(
                    Item(
                        id=str(row["id"]),
                        prompt=format_prompt(row["question"], row["options"]),
                        reference=row["answer"],
                        category=row.get("category", "default"),
                        meta={"options": row["options"], "question": row["question"]},
                    )
                )
                if limit and len(items) >= limit:
                    break
        return cls(name, items)

    def score(self, item: Item, output: str) -> tuple[float, dict[str, bool]]:
        choice = extract_choice(output, list(item.meta["options"]))
        checks = {"parsed": choice is not None, "correct": choice == item.reference}
        return float(checks["correct"]), checks
