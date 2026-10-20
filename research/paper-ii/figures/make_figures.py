#!/usr/bin/env python3
"""Draw the paper II figures from ``figure-data.json`` (written by ``figure_data.py`` from committed records only).

Print figures: static PNG (200 dpi), SVG and PDF. Palette: the validated first three categorical slots (blue #2a78d6,
orange #eb6834, aqua #1baf7a; all-pairs CVD ΔE ≥ 9.2) plus a neutral gray for comparators; identity is never carried by
color alone (legends and direct labels). Run from the repository root:

    .venv/bin/python research/paper-ii/figures/make_figures.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "figure-data.json").read_text(encoding="utf-8"))

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e7e6e2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "svg.fonttype": "none", "pdf.fonttype": 42})


def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def jitter(n: int, width: float = 0.16) -> list[float]:
    """A deterministic spread for strip plots (no randomness)."""
    return [(-width + 2 * width * i / max(n - 1, 1)) for i in range(n)]


def save(fig, name: str) -> None:
    for ext in ("png", "svg", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_1() -> None:
    """The 410M read's per-frame recovery on the three fresh confirmation sets, with each set's comparator."""
    sets = [("C3", "C₃ (103)\ntemplate 1"), ("C4", "C₄ (104)\ntemplate 1"), ("C2", "C₂ (105)\ntemplate 2")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, (key, label) in enumerate(sets):
        entry = DATA["F1"][key]
        t = sorted(entry["T"].values())
        c = sorted(entry["comparator"].values())
        ax.scatter([i - 0.18 + d for d in jitter(len(t), 0.1)], t, s=14, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3,
                   label="T₄₁₀ = {L07.H02, L07.H10, L17.H04}" if i == 0 else None)
        marker = "D" if key == "C3" else "o"
        ax.scatter([i + 0.18 + d for d in jitter(len(c), 0.1)], c, s=14, color=GRAY, marker=marker, edgecolor="white", linewidth=0.6, zorder=3,
                   label=entry["comparator_label"] if key in ("C3", "C4") else None)
        for xs, values in ((i - 0.18, t), (i + 0.18, c)):
            m = statistics.median(values)
            ax.plot([xs - 0.13, xs + 0.13], [m, m], color=INK, linewidth=2, zorder=2, solid_capstyle="round")
        ax.text(i - 0.34, statistics.median(t), f"{statistics.median(t):.3f}", ha="right", va="center", color=INK, fontsize=8)
    ax.set_xticks(range(len(sets)), [label for _, label in sets])
    ax.set_ylabel("rec: share of the one→two shift\ncarried by the set (per frame)")
    ax.set_ylim(-0.12, 1.08)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_title("The blind 410M read on three sets of fresh frames")
    tidy(ax)
    ax.legend(frameon=False, loc="center right", fontsize=8, bbox_to_anchor=(1.0, 0.42))
    save(fig, "F1-read-across-sets")


def figure_4() -> None:
    """Each read's recovery on a template-2 frame (C₂) against its paired template-1 frame (C₄)."""
    colors = {"p410": BLUE, "p160": ORANGE, "p70": AQUA}
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharex=True, sharey=True)
    for ax, tag in zip(axes, ("p410", "p160", "p70")):
        entry = DATA["F4"][tag]
        xs = [p["c4"] for p in entry["points"]]
        ys = [p["c2"] for p in entry["points"]]
        ax.plot([0.6, 1.05], [0.6, 1.05], color=GRAY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.scatter(xs, ys, s=18, color=colors[tag], edgecolor="white", linewidth=0.6, zorder=3)
        diff = statistics.median([y - x for x, y in zip(xs, ys)])
        below = sum(1 for x, y in zip(xs, ys) if y < x)
        ax.set_title(entry["label"], fontsize=9)
        ax.text(1.04, 0.62, f"median C₂ − C₄ = {diff:+.3f}".replace("-", "−") + f"\nC₂ lower in {below} of {len(xs)} pairs", ha="right", va="bottom", fontsize=7.5,
                color=INK)
        ax.set_xlim(0.6, 1.05)
        ax.set_ylim(0.6, 1.05)
        ax.set_aspect("equal")
        tidy(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_xlabel("rec on C₄ (template 1)")
    axes[0].set_ylabel("rec on C₂ (template 2)")
    fig.suptitle("Paired frames share the adjective token; the dashed line is equality", fontsize=9, color=INK2, y=0.02)
    save(fig, "F4-paired-frames")


def figure_2() -> None:
    """The cue-position consumption profiles R_c(l) on the discovery frames, with the read's stage layers."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [2, 1.2]})
    p1, p2 = DATA["F2"]["410M on D (template 1)"], DATA["F2"]["410M on D₂ (template 2)"]
    for entry, color, label in ((p1, BLUE, "410M on D (template 1)"), (p2, ORANGE, "410M on D₂ (template 2)")):
        a.plot(range(len(entry["r_c"])), entry["r_c"], color=color, linewidth=2, marker="o", markersize=3.5, label=label, zorder=3)
    for layer in (7, 17):
        a.axvline(layer + 0.5, color=GRID, linewidth=6, zorder=1)
        a.text(layer + 0.5, 1.07, f"stage L{layer}", ha="center", fontsize=7.5, color=INK2)
    a.set_xlabel("layer l")
    a.set_ylabel("R_c(l): share recovered by patching\nthe residual entering layer l at the cue")
    a.set_ylim(-0.05, 1.12)
    a.legend(frameon=False, fontsize=8, loc="lower left")
    a.set_title("410M: two large drops, on both templates", fontsize=9)
    tidy(a)
    for name, color in (("160M on D", ORANGE), ("70M on D", AQUA)):
        entry = DATA["F2"][name]
        b.plot(range(len(entry["r_c"])), entry["r_c"], color=color, linewidth=2, marker="o", markersize=3.5, label=name, zorder=3)
    b.set_xlabel("layer l")
    b.set_xticks(range(0, 12, 2))
    b.set_ylim(-0.05, 1.12)
    b.legend(frameon=False, fontsize=8, loc="lower left")
    b.set_title("160M: four stages\n70M: L3 and a small L5 (on D)", fontsize=9)
    tidy(b)
    save(fig, "F2-consumption-profiles")


def figure_3() -> None:
    """410M: the read and the read without each head, on C₄ (template 1) and C₂ (template 2)."""
    labels = list(DATA["F3"])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, label in enumerate(labels):
        entry = DATA["F3"][label]
        for offset, key, color, name in ((-0.17, "C4", BLUE, "C₄ (template 1)"), (0.17, "C2", ORANGE, "C₂ (template 2)")):
            values = sorted(entry[key].values())
            ax.scatter([i + offset + d for d in jitter(len(values), 0.08)], values, s=9, color=color, alpha=0.55, edgecolor="none", zorder=2)
            m = statistics.median(values)
            ax.plot([i + offset - 0.12, i + offset + 0.12], [m, m], color=color, linewidth=3, solid_capstyle="round", zorder=4,
                    label=name if i == 0 else None)
            ax.text(i + offset + (-0.15 if key == "C4" else 0.15), m, f"{m:.2f}", ha="right" if key == "C4" else "left", va="center",
                    fontsize=7.5, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("rec per frame (bar: median)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Two of the three heads are needed on both templates")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    tidy(ax)
    save(fig, "F3-members")


if __name__ == "__main__":
    figure_1()
    figure_2()
    figure_3()
    figure_4()
    print("wrote", sorted(p.name for p in HERE.glob("F*.png")))
