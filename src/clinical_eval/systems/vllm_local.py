"""A local model served in-process by vLLM: fast batched generation for long answers
(reasoning prompts) and for scoring many training checkpoints.

Each seed is passed to vLLM's sampler, so a run repeats exactly on the same hardware and
versions. vLLM keeps GPU memory for the life of the process; to score several models
one after another, use one process per model.
"""

from __future__ import annotations

from typing import Any


class VLLMSystem:
    def __init__(
        self,
        *,
        name: str,
        path: str,
        temperature: float = 0.7,
        max_new_tokens: int = 512,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 4096,
        dtype: str = "bfloat16",
        system_prompt: str | None = None,
    ):
        from vllm import LLM

        self.name = name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt
        self.llm = LLM(
            path,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            seed=0,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def _render(self, prompt: str) -> str:
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return str(
            self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    def answer_batch(self, prompts: list[str], *, seed: int) -> list[str]:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=self.temperature, max_tokens=self.max_new_tokens, seed=seed
        )
        outs = self.llm.generate([self._render(p) for p in prompts], params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    def answer(self, prompt: str, *, seed: int) -> str:
        return self.answer_batch([prompt], seed=seed)[0]
