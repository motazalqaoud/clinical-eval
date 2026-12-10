"""Systems under test: anything that turns a prompt into an answer."""

from __future__ import annotations

from typing import Protocol


class System(Protocol):
    name: str

    def answer(self, prompt: str, *, seed: int) -> str: ...


def make_system(spec: dict) -> System:
    """Build a system from its config block (``kind`` picks the implementation)."""
    kind = spec.get("kind")
    if kind == "echo":
        from clinical_eval.systems.echo import EchoSystem

        return EchoSystem(spec.get("name", "echo"), spec.get("answers"), spec.get("constant"))
    if kind == "openai":
        from clinical_eval.systems.openai_compat import OpenAICompatSystem

        return OpenAICompatSystem(
            name=spec.get("name", spec["model"]),
            model=spec["model"],
            base_url=spec.get("base_url", "http://localhost:11434/v1"),
            api_key_env=spec.get("api_key_env"),
            temperature=float(spec.get("temperature", 0.0)),
            max_tokens=int(spec.get("max_tokens", 256)),
            system_prompt=spec.get("system_prompt"),
        )
    raise ValueError(f"unknown system kind: {kind!r} (expected 'echo' or 'openai')")
