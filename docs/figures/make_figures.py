"""Draw the README results figure from the results table (nothing simulated).

Run: python docs/figures/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
EVALS = [
    ("MedQA USMLE test (833)", "#257de0"),
    ("PubMedQA labelled (829)", "#f47230"),
    ("MedMCQA dev (936)", "#00b894"),
]
# system: per eval (score, low, high); None for the interval when it was not computed
ROWS = [
    ("Random guess", [(0.254, 0.238, 0.271), (0.239, 0.223, 0.256), (0.248, 0.232, 0.264)]),
    ("Qwen2.5-0.5B-Instruct", [(0.283, 0.259, 0.306), (0.560, 0.529, 0.591), (0.303, 0.281, 0.325)]),
    ("Qwen2.5-1.5B-Instruct", [(0.483, 0.450, 0.515), (0.665, 0.634, 0.697), (0.436, 0.405, 0.467)]),
    ("  post-trained, seed 0", [(0.522, 0.489, 0.556), (0.665, 0.633, 0.696), (0.480, 0.449, 0.511)]),
    ("  post-trained, seed 1", [(0.507, None, None), (0.651, None, None), (0.480, None, None)]),
    ("Qwen2.5-7B-Instruct", [(0.604, 0.571, 0.638), (0.734, 0.703, 0.764), (0.562, 0.531, 0.594)]),
    ("  post-trained (LoRA)", [(0.637, 0.604, 0.669), (0.766, 0.738, 0.794), (0.605, 0.573, 0.636)]),
]  # fmt: skip


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    ys = list(range(len(ROWS)))[::-1]
    for k, (ax, (title, color)) in enumerate(zip(axes, EVALS, strict=True)):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for y, (_, vals) in zip(ys, ROWS, strict=True):
            score, lo, hi = vals[k]
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(score, y, "o", markersize=7, color=color if lo is not None else "white",
                    markeredgecolor=color, markeredgewidth=1.8)  # fmt: skip
            ax.text(score, y + 0.28, f"{score:.3f}", ha="center", fontsize=8, color=INK)
        ax.set_xlim(0.18, 0.84)
        ax.set_ylim(-0.6, len(ROWS) - 0.2)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.tick_params(colors=INK2)
        ax.set_xlabel("accuracy, mean of 3 seeds", color=INK2)
    axes[0].set_yticks(ys, [r[0] for r in ROWS])
    fig.text(
        0.01, 0.01,
        "Lines: 95% bootstrap interval over items. Hollow: no interval computed. "
        "Post-trained models come from clinical-posttrain (v2b at 1.5B, v4 at 7B).",
        fontsize=8.5, color=INK2,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "results.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
