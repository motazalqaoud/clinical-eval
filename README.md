# clinical-eval

[![ci](https://github.com/motazalqaoud/clinical-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/motazalqaoud/clinical-eval/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Score clinical question answering and RAG systems, and say how much to trust the score.

Most clinical QA results are a single accuracy number on a few hundred items, or a few
dozen. Two systems a few points apart are often not different at all. `clinical-eval`
reports every score with:

- a **bootstrap confidence interval** over items,
- the **spread across seeds** (repeat runs of the same system),
- a **paired comparison** between systems on the same items (bootstrap interval and an
  exact McNemar test),
- the **smallest difference the suite can detect** at the usual significance level and
  power, so a reader knows which gaps mean something.

> Status: early development (v0.0.2). The statistics, the multiple-choice suite, the
> OpenAI-compatible client, local transformers models, the CLI and the Docker image
> work and are tested. Coming next: the clinical-agent-platform suite (retrieval,
> refusal and citation checks), a public medical QA set and the first results table.

## Install

```bash
pip install "clinical-eval @ git+https://github.com/motazalqaoud/clinical-eval"
```

For development:

```bash
git clone https://github.com/motazalqaoud/clinical-eval && cd clinical-eval
pip install -e ".[dev]"
pytest
```

## Use

How big does a suite need to be?

```console
$ clinical-eval power --n 39 --p 0.8 --target 0.05
n=39 items, accuracy near 0.8: detectable difference 0.254 (unpaired)
to detect 0.050: about 1005 items per system (unpaired)
```

Run systems on a suite (the smoke config needs no model and no network):

```bash
clinical-eval run configs/smoke.yaml
```

Local models through Ollama or vLLM (any OpenAI-compatible endpoint): copy
`configs/local-models.example.yaml`, point it at your suite, and run it the same way.
API keys are read from environment variables named in the config, never from the file.

Local transformers models, full checkpoints or LoRA adapter folders, without a server
(`pip install "clinical-eval[hf]"`):

```yaml
systems:
  - kind: hf
    name: sft-step-400
    path: runs/demo/sft/checkpoint-400
    temperature: 0        # greedy; seeds then agree, and the report says so
    max_new_tokens: 16
    batch_size: 16
```

From Python, `clinical_eval.runner.run(config, out, systems=[...], meta={...})` runs a
config's suite with other systems in place of the config's own; this is how
[clinical-posttrain](https://github.com/motazalqaoud/clinical-posttrain) scores every
training checkpoint.

Each run writes `results.json` (every item, seed and output) and `report.md`.

In Docker (the image runs the smoke config by default):

```bash
docker build -t clinical-eval .
docker run --rm clinical-eval
docker run --rm -v "$PWD/configs:/app/configs" clinical-eval run configs/my-suite.yaml
```

## Suites

| Kind | Format | Score |
| --- | --- | --- |
| `mcqa` | JSONL: `id`, `question`, `options`, `answer`, optional `category` | first option letter in the answer vs the key |

`exclude_topics` (or a file named by `exclude_topics_file`) drops items that mention
given terms before scoring; the report states how many were removed.

## Limitations

Scores on question answering are not clinical outcomes. Intervals describe uncertainty
from the choice of items and seeds, not from how a suite was built or whether it
matches real use.

## Citation

If you use this software, please cite it; GitHub's "Cite this repository" button reads
[`CITATION.cff`](CITATION.cff).

## License

MIT
