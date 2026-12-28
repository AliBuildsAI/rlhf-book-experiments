# Part 2: reward models

Write-up: [Five lessons from 15 small reward model runs](https://alibuildsai.github.io/posts/five-lessons-reward-models/)

The setup is the preference reward model from [chapter 5](https://rlhfbook.com/c/05-reward-models) of the RLHF Book: Qwen3 0.6B on about 4,200 UltraFeedback pairs, for 2 epochs.

## Results

Accuracy in percent, the average of three random seeds. The three single runs are in brackets.

| Setting | What changed | Lesson | Held-out pairs | ...better answer is longer | ...better answer is shorter | RewardBench |
|---|---|---|---|---|---|---|
| [baseline](results/baseline) | Nathan's config, unchanged | 1, 2 | 76.7 (77.1, 76.6, 76.3) | 84.0 | 62.4 | 62.3 (64.2, 61.0, 61.7) |
| [balanced](results/balanced) | The better answer is the longer one in half of the pairs | 2, 3 | 74.2 (71.8, 74.0, 76.7) | 76.9 | 69.0 | 60.8 (50.9, 63.8, 67.6) |
| [wrong_labels_10](results/wrong_labels_10) | The two answers are swapped in 10% of the training pairs | 2, 4 | 72.5 (71.7, 71.1, 74.7) | 79.5 | 59.1 | 59.8 (69.5, 48.0, 61.8) |
| [wrong_labels_25](results/wrong_labels_25) | The two answers are swapped in 25% of the training pairs | 4 | 68.4 (68.5, 67.1, 69.7) | 73.7 | 58.2 | 61.4 (66.2, 58.8, 59.2) |
| [new_pairs](results/new_pairs) | Twice the pairs, one epoch | 5 | 78.4 (78.5, 78.1, 78.6) | 86.1 | 63.3 | 64.6 (64.5, 62.2, 67.3) |
| *Always pick the longer answer* | *no model* | 1 | *66.3* | *100* | *0* | *43.2* |

- **Held-out:** 3,684 UltraFeedback pairs that no run trains on. Labels are never swapped here.
- **RewardBench:** 2,978 pairs. This is the plain share of right pairs, not the leaderboard score, and answers are cut at 512 tokens as in training.
- **Seeds:** each folder without a suffix is the first run. `_seed1` and `_seed2` use the same pairs with another random start and batch order.

Print every comparison, including which differences count and which don't:

```bash
python3 02-reward-models/compare.py
```

Each folder in [results](results) has `metrics.jsonl` (training and validation metrics), `scores.json` (the reward and the length of both answers for every test pair) and `summary.json` (time and memory).

## Run one yourself

From the main folder, after `./setup.sh`. One run takes about 30 minutes on an A10 and costs about $0.60:

```bash
uvx modal run --detach 02-reward-models/modal_run.py --names balanced_seed1
uvx modal volume get rlhf-study runs/balanced_seed1 runs/
```

The names are the folder names in `results`. To check your setup for a few cents, use `--names smoke`.

Your numbers won't match mine exactly. GPU training isn't fully repeatable, so even the same seed gives a slightly different model.

- [changes.py](changes.py) has the change behind each setting.
- [configs](configs) has the two configs that differ from Nathan's. Every changed line is marked `was`.
- [score.py](score.py) tests the finished model.

## Draw the figures

```bash
uv run --project rlhf-book/code --extra diagnostics python 02-reward-models/make_figures.py
```
