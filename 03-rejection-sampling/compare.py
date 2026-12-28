"""Print every score and comparison in the post. Needs no GPU and no packages.

    python3 03-rejection-sampling/compare.py

Each setting has three runs. A gap between two settings is measured question by question: average the three runs of
each setting, subtract, and take the mean over the 1,319 test questions. The standard error (se) is over questions,
so it doesn't cover all of the luck in training. That's why the gap of each pair of runs is printed too.
"""
import json
from pathlib import Path
from statistics import mean, pstdev

RESULTS = Path(__file__).parent / "results"
SEEDS = ["", "_seed1", "_seed2"]
JUDGES = ["upside_down", "random", "judge", "perfect_judge"]


def load(run, file):
    return json.loads((RESULTS / run / file).read_text())


def runs(setting):
    """One list of right (1) or wrong (0) per run. The untrained models have a single run."""
    names = [setting] if setting.endswith("untrained") else [setting + seed for seed in SEEDS]
    return [[int(right) for right in load(name, "test.json")["correct"]] for name in names]


def gap(a, b, questions=slice(None)):
    a, b = ([run[questions] for run in runs(setting)] for setting in (a, b))
    diffs = [mean(x) - mean(y) for x, y in zip(zip(*a), zip(*b), strict=True)]
    line = f"{100 * mean(diffs):+5.1f}  (se {100 * pstdev(diffs) / len(diffs) ** 0.5:.1f})"
    if len(a) == len(b):
        line += "   by pair of runs: " + "  ".join(f"{100 * (mean(x) - mean(y)):+.1f}" for x, y in zip(a, b))
    return line


def right_in_training_set(setting):
    correct = load("small_rollouts" if setting.startswith("small_") else "rollouts", "rollouts.json")["correct"]
    return mean(mean(row[i] for row, i in zip(correct, load(setting + seed, "picked.json"))) for seed in SEEDS)


if __name__ == "__main__":
    for model, small in (("Qwen3 1.7B", ""), ("Qwen3 0.6B", "small_")):
        correct = load(f"{small}rollouts", "rollouts.json")["correct"]
        all_right, all_wrong = sum(all(row) for row in correct), sum(not any(row) for row in correct)
        print(f"\n{model}")
        print(f"  Its own answers: {100 * mean(map(mean, correct)):.1f}% right. Of {len(correct)} questions, {all_right} have only right")
        print(f"  answers, {all_wrong} only wrong ones, and {len(correct) - all_right - all_wrong} have both.\n")
        print(f"  {'trained on':<16}{'right in training set':>22}{'test score':>12}   runs")
        print(f"  {'nothing':<38}{100 * mean(runs(small + 'untrained')[0]):>12.1f}")
        for judge in JUDGES:
            scores = [100 * mean(run) for run in runs(small + judge)]
            share = 100 * right_in_training_set(small + judge)
            print(f"  {judge:<16}{share:>22.1f}{mean(scores):>12.1f}   " + "  ".join(f"{s:.1f}" for s in scores))
        print()
        for a, b in (("perfect_judge", "upside_down"), ("perfect_judge", "random"), ("judge", "random"), ("judge", "perfect_judge"), ("judge", "untrained")):
            print(f"  {a + ' - ' + b:<30}{gap(small + a, small + b)}")

    print("\nQwen3 1.7B, weights stored in fp32")
    for setting in ("random_fp32", "judge_fp32"):
        scores = [100 * mean(run) for run in runs(setting)]
        print(f"  {setting:<16}{'':>22}{mean(scores):>12.1f}   " + "  ".join(f"{s:.1f}" for s in scores))
    print()
    for a, b in (("judge_fp32", "random_fp32"), ("judge_fp32", "untrained"), ("random_fp32", "untrained")):
        print(f"  {a + ' - ' + b:<30}{gap(a, b)}")
    print("\n  judge_fp32 - random_fp32, on part of the test questions")
    for label, questions in (("first 200", slice(200)), ("other 1,119", slice(200, None)), ("all 1,319", slice(None))):
        print(f"  {label:<30}{gap('judge_fp32', 'random_fp32', questions)}")

    print("\nWhat training changed (average of three runs)")
    for setting in ("judge", "random", "judge_fp32", "random_fp32"):
        summaries = [load(setting + seed, "summary.json") for seed in SEEDS]
        moved, size = (mean(s[key] for s in summaries) for key in ("weights_moved_percent", "change_over_size"))
        losses = [[json.loads(line).get("sft/loss") for line in open(RESULTS / (setting + seed) / "metrics.jsonl")] for seed in SEEDS]
        losses = [[loss for loss in run if loss is not None] for run in losses]
        first, second = (mean(mean(run[part]) for run in losses) for part in (slice(100, 125), slice(125, 150)))
        print(f"  {setting:<16}{moved:5.1f}% of the weights changed. Size of the change: {size:.5f} of the weights. Loss in steps 101-125: {first:.3f}, 126-150: {second:.3f}")
