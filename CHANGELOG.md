# Changelog

## 0.1.0 (2026-12-14)

- First results: Qwen2.5 0.5B, 1.5B and 7B Instruct and a random guesser on MedQA,
  PubMedQA and MedMCQA dev, with intervals, seed spread and detectable differences.

## 0.0.2 (2026-12-13)

- `kind: hf` system: local transformers models, full checkpoints and LoRA adapters, no
  server needed.
- Systems with `answer_batch` are called once per seed.
- `run(config, out, systems=..., meta=...)` runs a config's suite with other systems and
  stores extra metadata in `results.json`.

## 0.0.1 (2026-12-09)

- Statistics: bootstrap intervals, seed spread, paired bootstrap, exact McNemar,
  detectable differences (unpaired and paired), items needed.
- Multiple-choice suite, OpenAI-compatible client, echo system, topic filter.
- CLI (`run`, `power`), Markdown report, Dockerfile, CI.
