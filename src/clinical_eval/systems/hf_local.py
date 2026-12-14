"""A local Hugging Face transformers model: a base model, a full checkpoint or a LoRA
adapter directory. Used to score training checkpoints without serving them.

Greedy decoding when ``temperature`` is 0 (seeds then give identical runs, which the
report shows as zero spread); sampling otherwise, seeded per call so a run can be
repeated exactly on the same hardware.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class HFLocalSystem:
    def __init__(
        self,
        *,
        name: str,
        path: str,
        temperature: float = 0.0,
        max_new_tokens: int = 16,
        batch_size: int = 8,
        system_prompt: str | None = None,
        device: str | None = None,
        dtype: str = "auto",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.batch_size = max(1, batch_size)
        self.system_prompt = system_prompt
        self._torch = torch

        src = Path(path)
        is_adapter = (src / "adapter_config.json").exists()
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        torch_dtype: Any = dtype if dtype == "auto" else getattr(torch, dtype)
        if is_adapter:
            from peft import AutoPeftModelForCausalLM

            model = AutoPeftModelForCausalLM.from_pretrained(path, dtype=torch_dtype)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    def _render(self, prompt: str) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        if getattr(self.tokenizer, "chat_template", None):
            return str(
                self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        return prompt

    def answer_batch(self, prompts: list[str], *, seed: int) -> list[str]:
        torch = self._torch
        outputs: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            chunk = [self._render(p) for p in prompts[start : start + self.batch_size]]
            enc = self.tokenizer(
                chunk, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.device)
            torch.manual_seed(seed * 1_000_003 + start)
            kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
            }
            if self.temperature > 0:
                kwargs.update(do_sample=True, temperature=self.temperature)
            else:
                kwargs.update(do_sample=False)
            with torch.no_grad():
                out = self.model.generate(**enc, **kwargs)
            new = out[:, enc["input_ids"].shape[1] :]
            outputs += self.tokenizer.batch_decode(new, skip_special_tokens=True)
        return outputs

    def answer(self, prompt: str, *, seed: int) -> str:
        return self.answer_batch([prompt], seed=seed)[0]
