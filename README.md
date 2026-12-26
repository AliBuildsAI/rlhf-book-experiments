# RLHF Book experiments

Small experiments on top of the code in Nathan Lambert's [RLHF Book](https://rlhfbook.com), one folder per chapter. Each one changes a single thing and measures the loss on data the model never trains on.

**All the training code is Nathan's.** This repo only adds configs, a few small changes, a test loss, and the results. If you're learning post-training, start with [his book](https://rlhfbook.com) and [his code](https://github.com/natolambert/rlhf-book).

| Part | Topic | Write-up |
|---|---|---|
| [01-sft](01-sft) | Supervised fine-tuning (chapter 4) | [Five lessons from 15 small SFT runs](https://alibuildsai.github.io/posts/five-lessons-sft/) |

## Setup

You need [uv](https://docs.astral.sh/uv/) and, to train, a [Modal](https://modal.com) account.

```bash
./setup.sh           # downloads Nathan's code at the version used here
uvx modal setup      # signs in to Modal
```

## How it works

Nathan's files are never edited. [run_with_test_loss.py](run_with_test_loss.py) wraps his training script from the outside:

- It scores 500 unseen No Robots rows before training and every N steps.
- `--change` swaps one function for a changed version from [01-sft/changes.py](01-sft/changes.py), for example `lora`.

[modal_run.py](modal_run.py) runs that on a cloud GPU.

## Licenses

The code is MIT. The dataset, [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots), is CC BY-NC 4.0 and isn't included here.
