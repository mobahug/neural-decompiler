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
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "figure-data.json").read_text(encoding="utf-8"))

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e7e6e2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "paper-ii"})


def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def jitter(n: int, width: float = 0.16) -> list[float]:
    """A deterministic spread for strip plots (no randomness)."""
    return [(-width + 2 * width * i / max(n - 1, 1)) for i in range(n)]


def save(fig, name: str) -> None:
    """PNG, SVG and PDF, byte-identical from run to run (no dates; fixed SVG ids)."""
    metadata = {"png": None, "svg": {"Date": None}, "pdf": {"CreationDate": None}}
    for ext in ("png", "svg", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white", metadata=metadata[ext])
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


def figure_5() -> None:
    """The protocol and data timeline: what each model ran, and when, relative to the freezes and locks (101-105)."""
    events = DATA["F5"]["events"]
    lanes = {"70m": 2.0, "160m": 1.0, "410m": 0.0}
    colors = {"70m": AQUA, "160m": ORANGE, "410m": BLUE}
    xs, x, previous = [], 0.0, None
    for event in events:  # one slot per event in commit order, with a wider gap between experiments
        if previous is not None:
            x += 1.0 if event["experiment"] == previous else 1.9
        xs.append(x)
        previous = event["experiment"]
    fig, ax = plt.subplots(figsize=(7.6, 2.95))
    for exp in dict.fromkeys(e["experiment"] for e in events):
        index = [i for i, e in enumerate(events) if e["experiment"] == exp]
        lo, hi = xs[index[0]] - 0.6, xs[index[-1]] + 0.6
        days = sorted(int(events[i]["date"][8:10]) for i in index)  # the commits' own dates, all in October 2026
        ax.axvspan(lo, hi, color="#f4f3ef", zorder=0)
        ax.text((lo + hi) / 2, 4.02, exp, ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
        ax.text((lo + hi) / 2, 3.98, f"{days[0]} Oct" if days[0] == days[-1] else f"{days[0]}–{days[-1]} Oct", ha="center", va="top",
                fontsize=7, color=INK2)
    for xi, event in zip(xs, events):
        kind = event["kind"]
        if kind in ("lock", "procedure"):
            ax.plot([xi, xi], [-0.35, 2.95], color=INK2 if kind == "lock" else GRAY, linewidth=0.8,
                    linestyle=(0, (2, 2)) if kind == "lock" else (0, (1, 1.5)), zorder=1)
        if kind == "frames":
            ax.scatter([xi], [3.0], marker="v", s=46, color=INK2, zorder=4)
            ax.text(xi, 3.18, event["label"], ha="center", va="bottom", fontsize=7, color=INK)
        elif kind == "procedure":
            ax.scatter([xi], [3.0], marker="D", s=34, color=INK, zorder=4)
            ax.text(xi, 3.18, event["label"], ha="center", va="bottom", fontsize=7, color=INK, fontweight="bold")
        elif kind == "lock":
            ax.scatter([xi], [3.0], marker="s", s=34, color=INK, zorder=4)
        for model in event["models"]:
            y, color = lanes[model], colors[model]
            if kind == "contract":
                ax.scatter([xi], [y], marker="x", s=26, color=GRAY, linewidth=1.2, zorder=4)
            elif kind == "gate":
                ax.scatter([xi], [y], marker="o", s=40, facecolor="white", edgecolor=GRAY, linewidth=1.3, zorder=4)
                ax.text(xi, y - 0.2, event["label"], ha="center", va="top", fontsize=6.5, color=INK2)
            elif kind == "discovery":
                ax.scatter([xi], [y], marker="o", s=58, color=color, edgecolor=INK, linewidth=0.7, zorder=4)
                ax.text(xi, y - 0.2, event["label"], ha="center", va="top", fontsize=6.5, color=INK, fontweight="bold")
            elif kind == "stage1":
                ax.scatter([xi], [y], marker="*", s=110, facecolor="white", edgecolor=color, linewidth=1.2, zorder=4)  # its set is the next star's
            elif kind == "confirmation":
                ax.scatter([xi], [y], marker="*", s=150, color=color, edgecolor=INK, linewidth=0.6, zorder=4)
                ax.text(xi, y - 0.22, event["label"], ha="center", va="top", fontsize=6.5, color=INK, fontweight="bold")
    ax.set_yticks([3.0, 2.0, 1.0, 0.0], ["frames, procedure\nand locks", "70M", "160M", "410M"])
    ax.set_ylim(-0.55, 4.3)
    ax.set_xlim(xs[0] - 0.9, xs[-1] + 0.9)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([], [], marker="v", linestyle="none", color=INK2, markersize=6, label="frames frozen"),
        Line2D([], [], marker="D", linestyle="none", color=INK, markersize=5, label="procedure committed (retrodiction record)"),
        Line2D([], [], marker="s", linestyle="none", color=INK, markersize=5, label="preregistration lock"),
        Line2D([], [], marker="x", linestyle="none", color=GRAY, markersize=5, markeredgewidth=1.2, label="neutral prompts only"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=GRAY, markersize=6,
               label="spent data (calibration, retrodiction, reproduction)"),
        Line2D([], [], marker="o", linestyle="none", color=GRAY, markeredgecolor=INK, markersize=7, label="discovery on frames the model had never run"),
        Line2D([], [], marker="*", linestyle="none", markerfacecolor="white", markeredgecolor=GRAY, markersize=9,
               label="confirmation stage 1 (reference runs, prediction table)"),
        Line2D([], [], marker="*", linestyle="none", color=GRAY, markeredgecolor=INK, markersize=10, label="confirmation, once, on frames no model had run"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, columnspacing=1.0,
              handletextpad=0.4)
    ax.set_title("What each model had run, and when, in Experiments 101–105", pad=16)
    save(fig, "F5-protocol-timeline")


def figure_6() -> None:
    """Experiment 106 on C₆: T's per-frame recovery at distance 1 and 2, and the parts of its distance-2 output read from
    the cue's position and from the inserted word " very"."""
    strips = [("d1_whole", "T\nd = 1", GRAY), ("d2_whole", "T\nd = 2", GRAY), ("d2_cue", "from\nthe cue", BLUE), ("d2_mid", "from\n“very”", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.3), sharey=True)
    for ax, tag in zip(axes, ("p70", "p160", "p410")):  # Table 7's order
        entry = DATA["F6"][tag]
        ticks = []
        for i, (key, label, color) in enumerate(strips):
            values = sorted(entry[key].values())
            ax.scatter([i + d for d in jitter(len(values), 0.17)], values, s=9, color=color, alpha=0.6, edgecolor="none", zorder=2)
            m = statistics.median(values)
            ax.plot([i - 0.24, i + 0.24], [m, m], color=INK, linewidth=2, solid_capstyle="round", zorder=4)
            ticks.append(f"{label}\n{m:.3f}")  # the median, under its strip
        ax.set_xticks(range(len(strips)), ticks, fontsize=7.5)
        ax.set_xlim(-0.6, len(strips) - 0.4)
        ax.set_ylim(-0.12, 1.08)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(entry["label"], fontsize=9)
        tidy(ax)
    axes[0].set_ylabel("rec per frame (bar: median, value below)")
    fig.suptitle("With “very” inserted, most of T's effect is read from the cue's position", fontsize=10, fontweight="bold", y=1.02)
    save(fig, "F6-position-test")


if __name__ == "__main__":
    figure_1()
    figure_2()
    figure_3()
    figure_4()
    figure_5()
    figure_6()
    print("wrote", sorted(p.name for p in HERE.glob("F*.png")))
