# Part 3: rejection sampling

Write-up: [Is the reward model the bottleneck? A cheap test for rejection sampling](https://alibuildsai.github.io/posts/best-of-n-or-training/)

The setup is rejection sampling from [chapter 9](https://rlhfbook.com/c/09-rejection-sampling) of the RLHF Book. A small model writes 8 answers to each of 1,000 school math questions (GSM8K). A 7B reward model, the *judge*, scores them. The small model is then trained on one answer per question, for 2 epochs.

## Results

Percent right on all 1,319 test questions, the average of three random seeds. The three single runs are in brackets.

| Setting | Which answer it trains on | 1.7B: right in training set | 1.7B: test score | 0.6B: right in training set | 0.6B: test score |
|---|---|---|---|---|---|
| [untrained](results/untrained) | None | | 81.7 | | 62.2 |
| [upside_down](results/upside_down) | The one the judge likes least | 70.1 | 81.8 (82.0, 82.7, 80.7) | 38.7 | 62.1 (63.4, 61.9, 61.1) |
| [random](results/random) | A random one | 84.5 | 81.7 (82.3, 81.3, 81.5) | 66.2 | 62.8 (62.3, 62.6, 63.4) |
| [judge](results/judge) | The one the judge likes most | 92.4 | 82.2 (81.9, 82.0, 82.8) | 86.3 | 64.6 (64.9, 64.6, 64.4) |
| [perfect_judge](results/perfect_judge) | A right one, if there is one | 94.4 | 81.9 (81.5, 82.0, 82.3) | 88.8 | 63.1 (63.5, 62.7, 63.2) |

With the weights stored in fp32, so that small updates aren't lost to rounding (1.7B only):

| Setting | Test score |
|---|---|
| [random_fp32](results/random_fp32) | 79.4 (81.3, 79.5, 77.3) |
| [judge_fp32](results/judge_fp32) | 80.8 (81.1, 81.7, 79.6) |

Print every score and comparison, with standard errors:

```bash
python3 03-rejection-sampling/compare.py
```

What's in [results](results):

- **Each run** has `test.json` (the model's number for every test question, and whether it's right), `picked.json` (which of the 8 answers it trained on), `metrics.jsonl` and `summary.json`. Folders that start with `small_` are the 0.6B model. Folders without a seed are the first run.
- **`rollouts` and `small_rollouts`** have the judge's score for all 8,000 training answers, and which ones are right.
- **`best_of_n`** has the same for 64 answers to each of 200 test questions. Nothing is trained there.

The full texts of the answers are too large for this repo. The scripts save them when you run them yourself.

## Run it yourself

From the main folder, after `./setup.sh`. First fetch the models, and let the model write and score its answers. That takes about an hour on an A10 and costs about $1.20:

```bash
uvx modal run 03-rejection-sampling/modal_run.py::download
uvx modal run --detach 03-rejection-sampling/modal_run.py --names rollouts
```

Then train and test. Each run takes about 15 minutes and costs about $0.30:

```bash
uvx modal run --detach 03-rejection-sampling/modal_run.py --names perfect_judge,upside_down
uvx modal volume get rlhf-study rejection_sampling/perfect_judge runs/
```

The names are the folder names in `results`. The ones that start with `small_` need `small_rollouts` first, and the ones with `fp32` need `--gpu L40S`. To check your setup for a few cents, use `--names smoke_rollouts` and then `--names smoke --extra "--test-questions 64"`.

Your numbers won't match mine exactly. GPU work isn't fully repeatable, so the model writes slightly different answers each time.

- [changes.py](changes.py) has the change behind each setting.
- [configs](configs) has the three configs that differ from Nathan's. Every changed line is marked `was`.
- [run.py](run.py) wraps Nathan's training script and tests on all the test questions instead of 200.
- [best_of_n.py](best_of_n.py) also scores the answers with my preference reward model from [part 2](../02-reward-models), if you save its weights with `torch.save(model.state_dict(), ...)` and pass the file with `--extra "--preference-model /vol/..."`.

## Draw the figures

```bash
uv run --project rlhf-book/code --extra diagnostics python 03-rejection-sampling/make_figures.py
```
