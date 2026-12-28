# RLHF Book experiments

Small experiments on top of the code in Nathan Lambert's [RLHF Book](https://rlhfbook.com), one folder per chapter. Each one changes a single thing and tests the result on data the model never trains on.

**All the training code is Nathan's.** This repo only adds configs, a few small changes, tests on unseen data, and the results. If you're learning post-training, start with [his book](https://rlhfbook.com) and [his code](https://github.com/natolambert/rlhf-book).

| Part | Topic | Write-up |
|---|---|---|
| [01-sft](01-sft) | Supervised fine-tuning (chapter 4) | [Five lessons from 15 small SFT runs](https://alibuildsai.github.io/posts/five-lessons-sft/) |
| [02-reward-models](02-reward-models) | Preference reward models (chapter 5) | [Five lessons from 15 small reward model runs](https://alibuildsai.github.io/posts/five-lessons-reward-models/) |
| [03-rejection-sampling](03-rejection-sampling) | Best-of-N and rejection sampling (chapter 9) | [Is the reward model the bottleneck? A cheap test for rejection sampling](https://alibuildsai.github.io/posts/best-of-n-or-training/) |

## Setup

You need [uv](https://docs.astral.sh/uv/) and, to train, a [Modal](https://modal.com) account.

```bash
./setup.sh           # downloads Nathan's code at the version used here
uvx modal setup      # signs in to Modal
```

## How it works

Nathan's files are never edited. Every part wraps his training scripts from the outside.

**Part 1:** [run_with_test_loss.py](run_with_test_loss.py) adds a test loss, and [modal_run.py](modal_run.py) runs it on a cloud GPU.

- It scores 500 unseen No Robots rows before training and every N steps.
- `--change` swaps one function for a changed version from [01-sft/changes.py](01-sft/changes.py), for example `lora`.

**Part 2:** [run.py](02-reward-models/run.py) trains a reward model and then scores it on unseen pairs. [modal_run.py](02-reward-models/modal_run.py) runs several of them at once.

**Part 3:** [run.py](03-rejection-sampling/run.py) trains on the picked answers and tests on all of GSM8K's test questions. [modal_run.py](03-rejection-sampling/modal_run.py) runs every step, from writing the answers to testing.

## Licenses

The code is MIT. The datasets aren't included here:

- [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) (part 1) is CC BY-NC 4.0.
- [UltraFeedback](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned) (part 2) is MIT.
- [RewardBench](https://huggingface.co/datasets/allenai/reward-bench) (part 2) is ODC-BY.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (part 3) is MIT.
