"""Draw the two figures of the SFT post from the saved run logs.

    uv run --project rlhf-book/code --extra diagnostics python 01-sft/make_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RUNS = HERE / "results"
FIGURES = HERE / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
UNTRAINED = 2.135

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12, "text.color": INK})


def read(run, file):
    return [json.loads(line) for line in open(RUNS / run / file)]


def test_loss(run):
    rows = read(run, "test_loss.jsonl")
    return [r["_step"] for r in rows], [r["test_loss"] for r in rows]


def new_figure(title, subtitle, phone):
    """The phone version is narrower with the same text size, so it stays readable on a small screen."""
    fig, ax = plt.subplots(figsize=(4.7, 4.9) if phone else (9, 5.2), dpi=250 if phone else 200)
    if phone:
        fig.subplots_adjust(left=0.115, right=0.71, top=0.76, bottom=0.115)
        fig.text(0.03, 0.965, "\n".join(title), fontsize=14, fontweight="bold", va="top", linespacing=1.2)
        fig.text(0.03, 0.855, "\n".join(subtitle), fontsize=10.5, color=MUTED, va="top", linespacing=1.3)
    else:
        fig.subplots_adjust(left=0.08, right=0.79, top=0.83, bottom=0.12)
        fig.text(0.08, 0.93, " ".join(title), fontsize=16, fontweight="bold")
        fig.text(0.08, 0.875, " ".join(subtitle), fontsize=12, color=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_xlabel("Optimizer step", color=MUTED)
    return fig, ax


def save(fig, name, phone):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}{'_phone' if phone else ''}.png")
    plt.close(fig)


def line(ax, x, y, color, name, note, dy=0.0):
    ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round")
    ax.plot(x[-1], y[-1], "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2, clip_on=False)
    ax.annotate(f"{name}\n{note}", (x[-1], y[-1] + dy), xytext=(12, 0), textcoords="offset points", va="center",
                annotation_clip=False, linespacing=1.35)


def untrained(ax, label_x, offset, name="Untrained model,"):
    ax.axhline(UNTRAINED, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
    ax.annotate(f"{name} {UNTRAINED}", (label_x, UNTRAINED), xytext=(0, offset), textcoords="offset points",
                color=MUTED, ha="right", fontsize=11, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


# Figure 1: the same config, with the weights stored in bf16 or fp32
def bf16_vs_fp32(phone):
    fig, ax = new_figure(("Same learning rate,", "different weight precision"),
                         ("Loss on 500 unseen rows. OLMo-2 1B, No Robots,", "learning rate 5e-6. Lower is better."), phone)
    for step, name in ((0, "Epoch 1"), (296, "Epoch 2"), (592, "Epoch 3")):
        if step:
            ax.axvline(step, color=GRID, linewidth=1)
        ax.text(step + 8, 2.012, name, color=MUTED, fontsize=10 if phone else 11)
    x, y = test_loss("bf16_lr5e-6")
    line(ax, x, y, ORANGE, "bf16 weights", f"ends at {y[-1]:.3f}")
    x, y = test_loss("fp32_lr5e-6")
    line(ax, x, y, BLUE, "fp32 weights", f"ends at {y[-1]:.3f}")
    best = min(range(len(y)), key=y.__getitem__)
    ax.plot(x[best], y[best], "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"Best: {y[best]:.3f}" + ("" if phone else ",\nafter one epoch"), (x[best], y[best]),
                xytext=(10, -8) if phone else (-14, -10), textcoords="offset points",
                ha="left" if phone else "right", va="top", fontsize=11, linespacing=1.3,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    untrained(ax, 888, 8)
    ax.set_ylim(2.01, 2.15)
    ax.set_xlim(0, 888)
    save(fig, "bf16_vs_fp32", phone)


# Figure 2: eight passes over a small dataset
def repeated_rows(phone):
    fig, ax = new_figure(("Training loss kept improving", "while test loss got worse"),
                         ("1,184 rows repeated 8 times, against 9,500 rows", "seen once. Same number of steps."), phone)
    note = "repeated rows:\n" if phone else "repeated rows: "
    train = [r["loss"] for r in read("rows1184_steps296", "metrics.jsonl")]
    passes = [sum(train[i : i + 37]) / 37 for i in range(0, 296, 37)]
    line(ax, [37 * i + 18.5 for i in range(8)], passes, AQUA, "Training loss,", f"{note}{passes[-1]:.2f}")
    x, y = test_loss("rows1184_steps296")
    line(ax, x, y, ORANGE, "Test loss,", f"{note}{y[-1]:.2f}", dy=0.03 if phone else 0)
    x, y = test_loss("baseline_one_epoch")
    line(ax, x, y, BLUE, "Test loss,", f"new rows: {y[-1]:.2f}", dy=-0.05 if phone else 0)
    if phone:
        untrained(ax, 128, 8, name="Untrained:")
    else:
        untrained(ax, 92, 8)
    ax.set_ylim(1.0, 2.5)
    ax.set_xlim(0, 296)
    save(fig, "repeated_rows", phone)


for phone in (False, True):
    bf16_vs_fp32(phone)
    repeated_rows(phone)
print("Saved 4 figures in", FIGURES)
