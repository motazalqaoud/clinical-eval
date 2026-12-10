"""A fixed-answer system for tests and the CI smoke run. Answers are looked up by
prompt; a seed-dependent fallback makes seed spread visible without any model."""

from __future__ import annotations

import hashlib


class EchoSystem:
    def __init__(
        self, name: str, answers: dict[str, str] | None = None, constant: str | None = None
    ):
        self.name = name
        self._answers = answers or {}
        self._constant = constant

    def answer(self, prompt: str, *, seed: int) -> str:
        if self._constant is not None:
            return self._constant
        if prompt in self._answers:
            return self._answers[prompt]
        digest = hashlib.sha256(f"{seed}:{prompt}".encode()).digest()
        return "ABCD"[digest[0] % 4]
