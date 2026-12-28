"""Draw the two figures of the rejection sampling post from the saved answers.

    uv run --project rlhf-book/code --extra diagnostics python 03-rejection-sampling/make_figures.py
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare import load, right_in_training_set, runs

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#1b8a5a"  # blue and orange are the colors of parts 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CLEAR = dict(facecolor="white", edgecolor="none", pad=1.5)  # hides the grid line behind a label
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "text.color": INK})


def mean_se(values):
    """Mean and standard error of one number per question."""
    values = np.asarray(values, dtype=float)
    return values.mean(), values.std() / len(values) ** 0.5


def chance_of_max(rewards, n):
    """Draw n of the N answers. The chance that each one is the top scorer. Tied answers share their chance."""
    rewards = np.asarray(rewards)
    N = len(rewards)
    p = np.zeros(N)
    for value in np.unique(rewards):
        tied = rewards == value
        below, up_to = (rewards < value).sum(), (rewards <= value).sum()
        # P(all n are <= value) - P(all n are < value)
        p[tied] = (math.comb(up_to, n) - math.comb(below, n)) / math.comb(N, n) / tied.sum()
    return p


def best_of_n(rewards, correct, n):
    """One question: the chance that the top scorer of n random answers is right."""
    return float(chance_of_max(rewards, n) @ np.asarray(correct, dtype=float))


def pass_at_n(correct, n):
    """One question: the chance that n random answers hold at least one right one."""
    N, right = len(correct), int(np.sum(correct))
    return 1 - math.comb(N - right, n) / math.comb(N, n)


def vote_at_n(answers, correct, n, rng, draws=100):
    """One question: how often the most common answer of n random ones is right. A tie is split evenly."""
    correct = np.asarray(correct, dtype=float)
    names, ids = np.unique([str(a) for a in answers], return_inverse=True)
    right = np.array([correct[ids == i].mean() for i in range(len(names))])
    if n == len(ids):
        draws = 1
    total = 0.0
    for _ in range(draws):
        votes = np.bincount(ids[rng.permutation(len(ids))[:n]], minlength=len(names))
        total += right[votes == votes.max()].mean()
    return total / draws


def new_figure(title, subtitle, phone):
    fig, ax = plt.subplots(figsize=(5, 5.6) if phone else (9, 5.2), dpi=200)
    left = 0.05 if phone else 0.08
    fig.text(left, 0.965, title, fontsize=15 if phone else 17, fontweight="bold", va="top", linespacing=1.25)
    fig.text(left, 0.845 if phone else 0.885, subtitle, fontsize=11.5 if phone else 12.5, color=MUTED, va="top", linespacing=1.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=12)
    ax.grid(axis="y", color=GRID, linewidth=1)
    return fig, ax


def answer_time(phone):
    """Accuracy when you sample n answers and keep one, for four ways to pick."""
    scores = load("best_of_n", "scores.json")
    records = [dict(zip(scores, row)) for row in zip(*scores.values())]  # one per question
    ns, rng = [1, 2, 4, 8, 16, 32, 64], np.random.default_rng(0)
    curve = lambda f: [100 * np.mean([f(r, n) for r in records]) for n in ns]
    lines = [
        ("Perfect judge", MUTED, "--", 0.4, curve(lambda r, n: pass_at_n(r["correct"], n))),
        ("7B math judge", BLUE, "-", -0.4, curve(lambda r, n: best_of_n(r["judge"], r["correct"], n))),
        ("Majority vote", GREEN, "-", 0.75, curve(lambda r, n: vote_at_n(r["predicted"], r["correct"], n, rng))),
        ("My 0.6B model\nfrom part 2", ORANGE, "-", -1.0, curve(lambda r, n: best_of_n(r["preference"], r["correct"], n))),
    ]
    subtitle = "Percent right on 200 test questions, when Qwen3 1.7B\nwrites n answers and one is kept" if phone else "Percent right on 200 test questions, when Qwen3 1.7B writes n answers and one is kept"
    fig, ax = new_figure("Picking the best of 8 answers\nadds 11 points" if phone else "Picking the best of 8 answers adds 11 points", subtitle, phone)
    fig.subplots_adjust(left=0.115 if phone else 0.09, right=0.70 if phone else 0.80, top=0.72 if phone else 0.80, bottom=0.13)
    for name, color, style, nudge, ys in lines:
        ax.plot(range(7), ys, color=color, linestyle=style, linewidth=2, marker="o", markersize=6 if style == "-" else 0, markeredgecolor="white", markeredgewidth=1, clip_on=False)
        ax.annotate(f"{name}, {round(ys[-1], 1):g}%", (6, ys[-1]), xytext=(9, nudge * 12), textcoords="offset points", fontsize=11 if phone else 12.5, va="center", annotation_clip=False, linespacing=1.15)
        print(name.replace("\n", " "), [round(float(y), 1) for y in ys])
    judge = lines[1][4]
    ax.annotate(f"{judge[3]:.0f}%", (3, judge[3]), xytext=(9, -15), textcoords="offset points", ha="center", va="center", fontsize=11.5, bbox=CLEAR)
    ax.annotate(f"{judge[0]:.0f}%", (0, judge[0]), xytext=(17, -17), textcoords="offset points", ha="center", va="center", fontsize=11.5, bbox=CLEAR)
    ax.set_xticks(range(7), ns)
    ax.set_xlabel("n, answers per question", fontsize=12, color=MUTED, labelpad=6)
    ax.set_yticks([80, 85, 90, 95, 100], [f"{v}%" for v in (80, 85, 90, 95, 100)])
    ax.set_ylim(78.5, 100)
    fig.savefig(FIGURES / f"answer_time{'_phone' if phone else ''}.png")
    plt.close(fig)


def test_score(setting):
    mean, se = mean_se(np.mean(runs(setting), axis=0))
    return 100 * mean, 100 * se


def after_training(phone):
    """Share of right answers in the training set against the test score after training on it."""
    points = [("Judge\nupside down", "upside_down"), ("Random", "random"), ("Judge", "judge"), ("Perfect\njudge", "perfect_judge")]
    subtitle = "Test score after training on 1,000 answers. The dashed\nline is the model before training" if phone else "Test score after training on 1,000 answers. The dashed line is the same model before training"
    fig, ax = new_figure("Better training answers,\nnearly the same model" if phone else "Better training answers, nearly the same model", subtitle, phone)
    fig.subplots_adjust(left=0.115 if phone else 0.09, right=0.97, top=0.72 if phone else 0.80, bottom=0.13)
    for name, color, small in (("Qwen3 1.7B", BLUE, ""), ("Qwen3 0.6B", ORANGE, "small_")):
        before = test_score(small + "untrained")[0]
        ax.axhline(before, color=color, linestyle=(0, (4, 3)), linewidth=1.3, alpha=0.75, zorder=1)
        ax.text(33.6, before + 5.4, name, fontsize=13, fontweight="bold", va="center", bbox=CLEAR)
        for label, setting in points:
            right = 100 * right_in_training_set(small + setting)
            y, se = test_score(small + setting)
            ax.errorbar([right], [y], yerr=[2 * se], color=color, linewidth=1.6, capsize=0, zorder=2)
            ax.scatter([right], [y], s=110, color=color, edgecolor="white", linewidth=2, zorder=3)
            style = dict(fontsize=10.5 if phone else 11.5, linespacing=1.2, bbox=None if "upside" in label else CLEAR, zorder=1.5)  # that label sits next to the axis numbers
            if label == "Judge":  # its neighbor, the perfect judge, gets the space below
                if name == "Qwen3 1.7B":
                    ax.text(right, y + 2.9, f"{label} {y:.1f}", ha="center", va="bottom", **style)
                else:
                    ax.text(right - (2.0 if phone else 1.4), y + 1.9, f"{label} {y:.1f}", ha="right", va="center", **style)
            else:
                ax.text(right + (2.4 if phone else 1.2) * label.startswith("Perfect"), y - 3.0, f"{label}\n{y:.1f}", ha="center", va="top", **style)
            print(name, label.replace("\n", " "), round(right, 1), round(y, 1), round(se, 2))
    ax.set_xlim(33, 103)
    ax.set_ylim(49, 93)
    ax.set_xticks([40, 50, 60, 70, 80, 90, 100], [f"{v}%" for v in (40, 50, 60, 70, 80, 90, 100)])
    ax.set_yticks([60, 70, 80, 90], ["60%", "70%", "80%", "90%"])
    ax.set_xlabel("Right answers in the training set", fontsize=12, color=MUTED, labelpad=6)
    fig.savefig(FIGURES / f"after_training{'_phone' if phone else ''}.png")
    plt.close(fig)


for phone in (False, True):
    answer_time(phone)
    after_training(phone)
print("saved 4 figures")
