"""Any OpenAI-compatible chat endpoint: Ollama, vLLM, llama.cpp server, or a hosted API.

The seed is sent with every request. Local servers usually honour it; hosted APIs may
treat it as best effort, which is exactly why clinical-eval reports seed spread.
"""

from __future__ import annotations

import os

import httpx


class OpenAICompatSystem:
    def __init__(
        self,
        *,
        name: str,
        model: str,
        base_url: str,
        api_key_env: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        system_prompt: str | None = None,
        timeout_s: float = 120.0,
    ):
        self.name = name
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        headers = {}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s
        )

    def answer(self, prompt: str, *, seed: int) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "seed": seed,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""
