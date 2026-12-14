"""Multiple-choice medical QA from a JSONL file.

One item per line::

    {"id": "q1", "question": "...", "options": {"A": "...", "B": "..."}, "answer": "B",
     "category": "pharmacology"}

Two prompt styles:

- ``letter`` (default): the prompt asks for a single letter; scoring takes the first
  standalone option letter (so "B", "(B)", "Answer: B." all count).
- ``reasoning``: the prompt asks for brief reasoning, then a final line "Answer: X";
  scoring takes the letter on the last such line, so options named while reasoning do
  not count. An answer with no "Answer:" line is unparsed and scores 0.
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


REASONING_PROMPT = (
    "Answer the multiple-choice question. Think it through briefly, in a few sentences, "
    "then give your final answer on its own line as 'Answer: X', where X is the letter "
    "of the single best option.\n\nQuestion: {question}\n\n{options}"
)
STYLES = {"letter": PROMPT, "reasoning": REASONING_PROMPT}


def format_prompt(question: str, options: dict[str, str], style: str = "letter") -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    return STYLES[style].format(question=question, options=opts)


def extract_final(output: str, letters: list[str]) -> str | None:
    """Letter on the last 'Answer: X' line (also 'Answer: (X)', '**Answer:** X')."""
    allowed = "".join(sorted(letters))
    found = re.findall(
        rf"answer\s*\**\s*[:：]\s*\**\s*\(?([{allowed}])\)?(?![A-Za-z])", output, re.I
    )
    return found[-1].upper() if found else None


def extract_choice(output: str, letters: list[str]) -> str | None:
    allowed = "".join(sorted(letters))
    match = re.search(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", output.strip())
    return match.group(1) if match else None


@dataclass
class MCQASuite:
    name: str
    items: list[Item]
    style: str = "letter"

    @classmethod
    def from_jsonl(
        cls, name: str, path: Path, limit: int | None = None, style: str = "letter"
    ) -> MCQASuite:
        if style not in STYLES:
            raise ValueError(f"unknown prompt style {style!r}; expected one of {sorted(STYLES)}")
        items: list[Item] = []
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                items.append(
                    Item(
                        id=str(row["id"]),
                        prompt=format_prompt(row["question"], row["options"], style),
                        reference=row["answer"],
                        category=row.get("category", "default"),
                        meta={"options": row["options"], "question": row["question"]},
                    )
                )
                if limit and len(items) >= limit:
                    break
        return cls(name, items, style)

    def score(self, item: Item, output: str) -> tuple[float, dict[str, bool]]:
        letters = list(item.meta["options"])
        if self.style == "reasoning":
            choice = extract_final(output, letters)
        else:
            choice = extract_choice(output, letters)
        checks = {"parsed": choice is not None, "correct": choice == item.reference}
        return float(checks["correct"]), checks
