"""Compare each setting with the baseline, three random seeds each. Needs no GPU and no packages.

    python3 02-reward-models/compare.py

A difference counts only if
    1. all three runs of the setting are on the same side of all three baseline runs, and
    2. the difference between the averages is more than 2 standard errors, taken over the runs.
I wrote this rule down after the first run of each setting, and before the two extra seeds had results.
"""
import json
import math
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).parent / "results"
SETTINGS = ["baseline", "balanced", "wrong_labels_10", "wrong_labels_25", "new_pairs"]
SEEDS = ["", "_seed1", "_seed2"]


def accuracy(margins):
    return 100 * mean((m > 0) + 0.5 * (m == 0) for m in margins)  # a tie is half right


def load(run, test):
    """One (margin, length gap) per pair. Above 0: the better answer has the higher reward, or is the longer one."""
    s = json.loads((RESULTS / run / "scores.json").read_text())[test]
    return [(c - r, a - b) for c, r, a, b in zip(s["r_chosen"], s["r_rejected"], s["len_chosen"], s["len_rejected"])]


def measure(run):
    out = {}
    for test in ("heldout", "rewardbench"):
        pairs = load(run, test)
        longer = accuracy(m for m, gap in pairs if gap > 0)
        shorter = accuracy(m for m, gap in pairs if gap < 0)
        out[f"{test}: accuracy"] = accuracy(m for m, _ in pairs)
        out[f"{test}: accuracy, better answer is longer"] = longer
        out[f"{test}: accuracy, better answer is shorter"] = shorter
        out[f"{test}: gap between those two"] = longer - shorter
        out[f"{test}: accuracy when more than 90% sure"] = accuracy(m for m, _ in pairs if abs(m) > math.log(9))
        out[f"{test}: loss x 100"] = 100 * mean(math.log1p(math.exp(-m)) for m, _ in pairs)
    rows = [json.loads(line) for line in open(RESULTS / run / "metrics.jsonl")]
    out["validation set of the training script: accuracy"] = 100 * [r["val/accuracy"] for r in rows if "val/accuracy" in r][-1]
    return out


if __name__ == "__main__":
    for test in ("heldout", "rewardbench"):
        pairs = load("baseline", test)
        print(f"{test}: {len(pairs)} pairs. Always picking the longer answer gets {accuracy(gap for _, gap in pairs):.1f}")
    results = {name: [measure(name + seed) for seed in SEEDS] for name in SETTINGS}
    for what in results["baseline"][0]:
        print(f"\n{what}")
        base = [r[what] for r in results["baseline"]]
        for name, runs in results.items():
            values = [r[what] for r in runs]
            line = f"  {name:<16} {mean(values):6.1f}   runs: " + "  ".join(f"{v:.1f}" for v in values)
            if name != "baseline":
                diff = mean(values) - mean(base)
                se = math.sqrt(stdev(values) ** 2 / 3 + stdev(base) ** 2 / 3)
                apart = min(values) > max(base) or max(values) < min(base)
                line += f"   diff {diff:+.1f} (se {se:.1f}) {'counts' if apart and abs(diff) > 2 * se else 'not clear'}"
            print(line)
