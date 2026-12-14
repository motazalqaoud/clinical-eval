"""Run a config: every system, every seed, every item; then attach the statistics."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from clinical_eval import __version__, stats
from clinical_eval.filters import exclude_topics
from clinical_eval.report import render_markdown
from clinical_eval.suites import Suite, make_suite
from clinical_eval.systems import System, answer_all, make_system
from clinical_eval.types import ItemResult


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return cfg, path.parent


def _exclusion_terms(cfg: dict[str, Any], base: Path) -> list[str]:
    terms = list(cfg.get("exclude_topics", []))
    extra = cfg.get("exclude_topics_file")
    if extra and (base / extra).exists():
        terms += yaml.safe_load((base / extra).read_text(encoding="utf-8")) or []
    return terms


def run_system(system: System, suite: Suite, seeds: list[int]) -> list[ItemResult]:
    results: list[ItemResult] = []
    batched = callable(getattr(system, "answer_batch", None))
    for seed in seeds:
        if batched:
            start = time.perf_counter()
            outputs = answer_all(system, [i.prompt for i in suite.items], seed=seed)
            latency = (time.perf_counter() - start) * 1000 / max(1, len(outputs))
            for item, output in zip(suite.items, outputs, strict=True):
                score, checks = suite.score(item, output)
                results.append(
                    ItemResult(
                        item.id, item.category, seed, score, output, checks, round(latency, 2)
                    )
                )
            continue
        for item in suite.items:
            start = time.perf_counter()
            output = system.answer(item.prompt, seed=seed)
            latency = (time.perf_counter() - start) * 1000
            score, checks = suite.score(item, output)
            results.append(
                ItemResult(item.id, item.category, seed, score, output, checks, round(latency, 2))
            )
    return results


def _matrix(results: list[ItemResult], item_ids: list[str], seeds: list[int]) -> np.ndarray:
    """Scores as a (seeds x items) matrix."""
    pos = {i: k for k, i in enumerate(item_ids)}
    spos = {s: k for k, s in enumerate(seeds)}
    m = np.full((len(seeds), len(item_ids)), np.nan)
    for r in results:
        m[spos[r.seed], pos[r.item_id]] = r.score
    return m


def summarise(
    per_system: dict[str, list[ItemResult]],
    item_ids: list[str],
    seeds: list[int],
    *,
    level: float = 0.95,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    systems: dict[str, Any] = {}
    item_means: dict[str, np.ndarray] = {}
    first_seed: dict[str, np.ndarray] = {}
    for name, results in per_system.items():
        m = _matrix(results, item_ids, seeds)
        per_item = m.mean(axis=0)  # average over seeds, then resample items
        item_means[name], first_seed[name] = per_item, m[0]
        ci = stats.bootstrap_ci(per_item, level=level, n_boot=n_boot)
        spread = stats.seed_summary(m.mean(axis=1))
        systems[name] = {
            "score": asdict(ci),
            "seeds": asdict(spread),
            "per_seed": [round(float(x), 4) for x in m.mean(axis=1)],
            "mdd_vs_independent_system": round(stats.mdd_unpaired(len(item_ids), ci.estimate), 4),
        }

    comparisons = []
    names = list(per_system)
    for other in names[1:]:
        base = names[0]
        paired = stats.paired_bootstrap(
            item_means[other], item_means[base], level=level, n_boot=n_boot
        )
        a, b = first_seed[other], first_seed[base]
        entry: dict[str, Any] = {
            "system": other,
            "baseline": base,
            "diff": asdict(paired.diff),
            "p_bootstrap": round(paired.p_value, 4),
        }
        if np.isin(a, (0.0, 1.0)).all() and np.isin(b, (0.0, 1.0)).all():
            a_only, b_only, p = stats.mcnemar_exact(a, b)
            discordant = (a_only + b_only) / len(item_ids)
            entry["mcnemar_seed0"] = {
                "system_only": a_only,
                "baseline_only": b_only,
                "p": round(p, 4),
            }
            entry["mdd_paired"] = round(stats.mdd_paired(len(item_ids), max(discordant, 1e-9)), 4)
        comparisons.append(entry)
    return {"systems": systems, "comparisons": comparisons}


def run(
    config_path: str | Path,
    out: str | Path | None = None,
    *,
    systems: list[Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a config. ``systems`` (config blocks or built systems) replaces the config's
    systems; clinical-posttrain uses it to score a training checkpoint with an eval
    config that defines only the suite and seeds. ``meta`` is stored as-is in
    results.json (for example the checkpoint step)."""
    cfg, base = load_config(config_path)
    if systems is not None:
        cfg = {**cfg, "systems": systems}
    seeds = [int(s) for s in cfg.get("seeds", [0, 1, 2])]
    suite = make_suite(cfg["suite"], base)
    suite.items, filt = exclude_topics(suite.items, _exclusion_terms(cfg, base))
    if not suite.items:
        raise ValueError("no items left after filtering")
    item_ids = [i.id for i in suite.items]

    per_system: dict[str, list[ItemResult]] = {}
    for spec in cfg["systems"]:
        # A config block, or an already built system (a loaded model reused across suites).
        system = make_system(spec) if isinstance(spec, dict) else spec
        per_system[system.name] = run_system(system, suite, seeds)
    cfg = {
        **cfg,
        "systems": [
            s if isinstance(s, dict) else {"kind": type(s).__name__, "name": s.name}
            for s in cfg["systems"]
        ],
    }

    boot = cfg.get("bootstrap", {})
    summary = summarise(
        per_system,
        item_ids,
        seeds,
        level=float(boot.get("level", 0.95)),
        n_boot=int(boot.get("n_boot", 10_000)),
    )
    report = {
        "clinical_eval_version": __version__,
        "config": cfg,
        "suite": {"name": suite.name, "n_items": len(item_ids), "filter": filt.as_dict()},
        "seeds": seeds,
        "meta": meta or {},
        **summary,
        "items": {name: [asdict(r) for r in rs] for name, rs in per_system.items()},
    }
    # Relative "out" in a config is relative to the config file, like every other path.
    out_dir = Path(out) if out else base / cfg.get("out", "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report
