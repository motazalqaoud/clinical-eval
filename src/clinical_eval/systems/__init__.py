"""Systems under test: anything that turns a prompt into an answer."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class System(Protocol):
    name: str

    def answer(self, prompt: str, *, seed: int) -> str: ...


def answer_all(system: System, prompts: list[str], *, seed: int) -> list[str]:
    """Answer many prompts, in batches when the system supports it (local models)."""
    batch = getattr(system, "answer_batch", None)
    if callable(batch):
        return list(batch(prompts, seed=seed))
    return [system.answer(p, seed=seed) for p in prompts]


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
    if kind == "hf":
        from clinical_eval.systems.hf_local import HFLocalSystem

        return HFLocalSystem(
            name=spec.get("name", Path(spec["path"]).name),
            path=str(spec["path"]),
            temperature=float(spec.get("temperature", 0.0)),
            max_new_tokens=int(spec.get("max_new_tokens", 16)),
            batch_size=int(spec.get("batch_size", 8)),
            system_prompt=spec.get("system_prompt"),
            device=spec.get("device"),
            dtype=str(spec.get("dtype", "auto")),
        )
    if kind == "vllm":
        from clinical_eval.systems.vllm_local import VLLMSystem

        return VLLMSystem(
            name=spec.get("name", Path(spec["path"]).name),
            path=str(spec["path"]),
            temperature=float(spec.get("temperature", 0.7)),
            max_new_tokens=int(spec.get("max_new_tokens", 512)),
            gpu_memory_utilization=float(spec.get("gpu_memory_utilization", 0.85)),
            max_model_len=int(spec.get("max_model_len", 4096)),
            dtype=str(spec.get("dtype", "bfloat16")),
            system_prompt=spec.get("system_prompt"),
        )
    raise ValueError(f"unknown system kind: {kind!r} (expected 'echo', 'openai', 'hf' or 'vllm')")
