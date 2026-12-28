"""Draw the two figures of the reward model post from the saved scores.

    uv run --project rlhf-book/code --extra diagnostics python 02-reward-models/make_figures.py
"""
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)
BLUE, ORANGE = "#257de0", "#f47230"  # the same colors as part 1
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CLEAR = dict(facecolor="white", edgecolor="none", pad=2)  # hides the grid line behind a label
BASELINE = ["baseline", "baseline_seed1", "baseline_seed2"]
BALANCED = ["balanced", "balanced_seed1", "balanced_seed2"]
WRONG_10 = ["wrong_labels_10", "wrong_labels_10_seed1", "wrong_labels_10_seed2"]

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "text.color": INK})


def accuracy(run, test, keep=lambda gap: True):
    s = json.loads((RESULTS / run / "scores.json").read_text())[test]
    rows = zip(s["r_chosen"], s["r_rejected"], s["len_chosen"], s["len_rejected"])
    return 100 * mean((c > r) + 0.5 * (c == r) for c, r, a, b in rows if keep(a - b))


def new_figure(title, subtitle, phone, bottom=0.12):
    fig, ax = plt.subplots(figsize=(5, 5.4) if phone else (9, 5.0), dpi=200)
    left = 0.05 if phone else 0.08
    fig.text(left, 0.94 if phone else 0.925, title, fontsize=15 if phone else 17, fontweight="bold", va="center")
    fig.text(left, 0.845 if phone else 0.86, subtitle, fontsize=11.5 if phone else 12.5, color=MUTED, va="center", linespacing=1.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=12)
    return fig, ax


def one_run(phone):
    """RewardBench accuracy: the first run of each setting, and the two runs that came after it."""
    subtitle = "RewardBench accuracy. Each dot is one training run with\nanother random start." if phone else "RewardBench accuracy. Each dot is one training run with another random start."
    fig, ax = new_figure("The surprises didn't repeat", subtitle, phone)
    fig.subplots_adjust(left=0.05 if phone else 0.08, right=0.97, top=0.72 if phone else 0.74, bottom=0.12)
    rows = [("Baseline", BASELINE), ("Balanced lengths", BALANCED), ("10% wrong labels", WRONG_10)]
    for y, (name, runs) in zip((2, 1, 0), rows):
        first, *later = [accuracy(run, "rewardbench") for run in runs]
        ax.plot([min(first, *later), max(first, *later)], [y, y], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
        ax.scatter(later, [y] * 2, s=130, color=BLUE, edgecolor="white", linewidth=2, zorder=2)
        ax.scatter([first], [y], s=130, color=ORANGE, edgecolor="white", linewidth=2, zorder=3)
        ax.text(45.2, y + 0.28, name, fontsize=13, va="center", bbox=CLEAR)
        ax.text(first, y - 0.24, f"{first:.0f}%", ha="center", va="center", fontsize=11.5, color=INK, bbox=CLEAR)
    ax.set_xlim(45, 72)
    ax.set_ylim(-0.5, 2.6)
    ax.set_yticks([])
    ax.set_xticks([50, 55, 60, 65, 70], [f"{v}%" for v in (50, 55, 60, 65, 70)])
    ax.grid(axis="x", color=GRID, linewidth=1)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=c) for c in (ORANGE, BLUE)]
    fig.legend(handles, ["First run", "Two more runs"], loc="upper left", bbox_to_anchor=(0.012 if phone else 0.062, 0.80 if phone else 0.825),
               ncol=2, frameon=False, fontsize=12, handletextpad=0.2, columnspacing=1.4)
    fig.savefig(FIGURES / f"one_run{'_phone' if phone else ''}.png")
    plt.close(fig)


def length_gap(phone):
    """Held-out accuracy, split by whether the better answer is the longer or the shorter one."""
    subtitle = "Accuracy on unseen pairs, average of three runs" if phone else "Accuracy on unseen pairs from the same dataset, average of three runs"
    fig, ax = new_figure("How much worse is it when the\nbetter answer is shorter?" if phone else "How much worse is it when the better answer is shorter?", subtitle, phone)
    fig.subplots_adjust(left=0.05 if phone else 0.08, right=0.97, top=0.66 if phone else 0.74, bottom=0.12)
    for y, (name, runs) in zip((1, 0), (("Baseline", BASELINE), ("Balanced lengths", BALANCED))):
        longer = mean(accuracy(run, "heldout", lambda gap: gap > 0) for run in runs)
        shorter = mean(accuracy(run, "heldout", lambda gap: gap < 0) for run in runs)
        ax.plot([shorter, longer], [y, y], color=GRID, linewidth=6, zorder=1)
        ax.scatter([shorter], [y], s=170, color=ORANGE, edgecolor="white", linewidth=2, zorder=3)
        ax.scatter([longer], [y], s=170, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.text(shorter, y - 0.2, f"{shorter:.0f}%", ha="center", va="center", fontsize=13, bbox=CLEAR)
        ax.text(longer, y - 0.2, f"{longer:.0f}%", ha="center", va="center", fontsize=13, bbox=CLEAR)
        ax.text((shorter + longer) / 2, y + 0.12, f"{longer - shorter:.0f} points", ha="center", va="center", fontsize=12, color=MUTED, bbox=CLEAR)
        ax.text(55.3, y + 0.3, name, fontsize=13, va="center", bbox=CLEAR)
        print(name, round(shorter, 1), round(longer, 1))
    ax.set_xlim(55, 88)
    ax.set_ylim(-0.45, 1.5)
    ax.set_yticks([])
    ax.set_xticks([60, 70, 80], ["60%", "70%", "80%"])
    ax.grid(axis="x", color=GRID, linewidth=1)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=c) for c in (ORANGE, BLUE)]
    names = ["Better answer is shorter", "Better answer is longer"]
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.012 if phone else 0.062, 0.80 if phone else 0.825),
               ncol=1 if phone else 2, frameon=False, fontsize=12, handletextpad=0.2, columnspacing=1.4)
    fig.savefig(FIGURES / f"length_gap{'_phone' if phone else ''}.png")
    plt.close(fig)


for phone in (False, True):
    one_run(phone)
    length_gap(phone)
print("saved 4 figures")
