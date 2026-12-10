"""Markdown report: every score with its interval, seed spread and detectable difference."""

from __future__ import annotations

from typing import Any


def _ci(d: dict[str, float]) -> str:
    return f"{d['estimate']:.3f} [{d['low']:.3f}, {d['high']:.3f}]"


def render_markdown(report: dict[str, Any]) -> str:
    suite = report["suite"]
    level = int(round(next(iter(report["systems"].values()))["score"]["level"] * 100))
    filt = suite["filter"]
    lines = [
        f"## {suite['name']}: {suite['n_items']} items, {len(report['seeds'])} seeds",
        "",
    ]
    if filt["removed"]:
        lines += [f"Filtered out {filt['removed']} items by topic before scoring.", ""]
    lines += [
        f"| System | Score ({level}% CI) | Seed spread (sd, min to max) | Detectable difference vs another system |",
        "| --- | --- | --- | --- |",
    ]
    for name, s in report["systems"].items():
        sd = s["seeds"]
        lines.append(
            f"| {name} | {_ci(s['score'])} | {sd['std']:.3f}, {sd['min']:.3f} to {sd['max']:.3f} "
            f"| {s['mdd_vs_independent_system']:.3f} |"
        )
    if report["comparisons"]:
        lines += [
            "",
            f"| Comparison | Difference ({level}% CI) | p (bootstrap) | Detectable difference (paired) |",
            "| --- | --- | --- | --- |",
        ]
        for c in report["comparisons"]:
            mdd = f"{c['mdd_paired']:.3f}" if "mdd_paired" in c else "n/a"
            lines.append(
                f"| {c['system']} vs {c['baseline']} | {_ci(c['diff'])} | {c['p_bootstrap']:.3f} | {mdd} |"
            )
    lines += [
        "",
        "Detectable difference: the smallest true difference this suite finds 80% of the "
        "time at alpha 0.05. Differences smaller than it are not evidence either way.",
    ]
    return "\n".join(lines) + "\n"
