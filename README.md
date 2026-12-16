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

> Status: v0.1.0. Statistics, multiple-choice suite, OpenAI-compatible, local
> transformers and vLLM systems, CLI and Docker image work and are tested; results below.
> Coming next: a retrieval and refusal suite for clinical RAG systems.

## Results

Three public medical QA sets, three open models and a random guesser. Accuracy over
3 seeds (temperature 0.7), 95% bootstrap interval over items. Items mentioning a
private list of excluded topics were removed before scoring (count shown).

| System | MedQA USMLE test (833 of 1,273) | PubMedQA labelled (829 of 1,000) | MedMCQA dev, 1,000 sampled (936) |
| --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 0.604 [0.571, 0.638] | 0.734 [0.703, 0.764] | 0.562 [0.531, 0.594] |
| Qwen2.5-1.5B-Instruct | 0.483 [0.450, 0.515] | 0.665 [0.634, 0.697] | 0.436 [0.405, 0.467] |
| Qwen2.5-0.5B-Instruct | 0.283 [0.259, 0.306] | 0.560 [0.529, 0.591] | 0.303 [0.281, 0.325] |
| Qwen2.5-1.5B-Instruct, post-trained, seed 0 ([v2b](https://github.com/motazalqaoud/clinical-posttrain#results)) | 0.522 [0.489, 0.556] | 0.665 [0.633, 0.696] | 0.480 [0.449, 0.511] |
| Qwen2.5-1.5B-Instruct, post-trained, seed 1 (same recipe) | 0.507 | 0.651 | 0.480 |
| Qwen2.5-7B-Instruct, post-trained ([v4](https://github.com/motazalqaoud/clinical-posttrain#experiments), LoRA) | 0.637 [0.604, 0.669] | 0.766 [0.738, 0.794] | 0.605 [0.573, 0.636] |
| Random guess (A to D) | 0.254 [0.238, 0.271] | 0.239 [0.223, 0.256] | 0.248 [0.232, 0.264] |
| Detectable difference, independent systems | 0.069 | 0.065 | 0.064 |
| Detectable difference, paired (7B vs 1.5B) | 0.057 | 0.041 | 0.052 |

![Accuracy with 95% intervals for every system above](docs/figures/results.png)

What the uncertainty columns say:

- Every gap between the base models above is two to four times the detectable
  difference, so their ranking is not noise.
- The spread across seeds (0.001 to 0.011) is far smaller than the interval from the
  choice of items (about ±0.03): the test set, not decoding, limits these numbers.
- On the same items, a paired comparison detects smaller differences than treating the
  systems as independent; between two checkpoints of one training run the paired
  detectable difference falls to 0.006 to 0.009 (see
  [clinical-posttrain](https://github.com/motazalqaoud/clinical-posttrain)).

Setup: one A100 80GB, sampling at temperature 0.7, up to 16 new tokens,
answer parsed as the first standalone option letter. Reproduce with
`experiments/v1/run.py` in clinical-posttrain.

## How it works

```mermaid
flowchart LR
    cfg["Config (YAML)<br/>suite, systems, seeds,<br/>topic exclusions"] --> suite["Suite<br/>mcqa: JSONL items,<br/>prompt, answer parser"]
    cfg --> sys["Systems<br/>openai-compatible, hf,<br/>vllm, echo"]
    suite --> filt["Topic filter<br/>drops items, counts them"]
    filt --> run["Runner<br/>every item x every seed,<br/>batched per system"]
    sys --> run
    run --> stats["Statistics<br/>bootstrap interval, seed spread,<br/>paired bootstrap + McNemar,<br/>detectable difference"]
    stats --> out["results.json<br/>(every item, seed, output)<br/>report.md"]
```

| Module | What it does |
| --- | --- |
| `suites/mcqa.py` | Loads multiple-choice items, builds the prompt (letter or brief reasoning), parses the answer |
| `systems/` | One interface, four back ends: OpenAI-compatible endpoints, local transformers (full or LoRA), vLLM, and an offline echo system for tests |
| `filters.py` | Topic exclusions applied before scoring, with the count reported |
| `runner.py` | Runs every system on every item and seed; accepts already-built systems so a training loop can score checkpoints |
| `stats.py` | Bootstrap intervals, seed spread, paired comparisons, McNemar, detectable difference and the items needed for a target |
| `report.py` | Markdown report from `results.json` |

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
matches real use. In the results above: exam-style questions only; the topic filter
removed 35% of MedQA (440 items), so these numbers are not comparable with published
full-set scores; the random guesser picks among A to D, so on 3-option PubMedQA its
expected score is 0.25, not 0.33; Qwen2.5-0.5B left 17% of MedQA answers without an
option letter, which counts as wrong.

## Citation

If you use this software, please cite it; GitHub's "Cite this repository" button reads
[`CITATION.cff`](CITATION.cff).

## License

MIT
