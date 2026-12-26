"""Like run_logged.py, but also measure the loss on rows the model never trains on.

    python run_with_test_loss.py --every 37 [--change lora] [--stop-after 296] <run_dir> <module> [module args...]

Nathan's code never looks at unseen rows, so it can't show overfitting. This wraps two of his
functions from the outside (his files stay unchanged) and scores the 500 No Robots test rows
before training and then after every <every> optimizer steps.

--change applies one function from 01-sft/changes.py first. --stop-after ends the run early but
keeps the learning rate schedule of the full run.

Writes <run_dir>/test_loss.jsonl, one line per check:
    test_loss        total loss / total trained tokens: every token counts the same
    test_loss_mean4  averaged the way his training loss is (groups of 4 rows), to compare with it
    row_loss         mean loss of each row, to compare two runs row by row
    train_peak_gib   most GPU memory used by training since the last check
"""
import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import wandb
from datasets import load_dataset

import instruction_tuning.utils as utils

HERE = Path(__file__).parent
encode_with_mask = utils._encode_batch  # test rows are always masked, whatever --change does


def encode_test_rows(cfg, tokenizer):
    raw = load_dataset(cfg.dataset_name, split="test")
    rows = raw.map(
        encode_with_mask,
        batched=True,
        remove_columns=raw.column_names,
        fn_kwargs={"tokenizer": tokenizer, "max_length": cfg.max_length},
    )
    return list(rows.with_format("torch"))


@torch.no_grad()
def score_rows(model, rows, pad_id, batch_size=4):
    """Return (loss sum, number of trained tokens) for every row, in the original row order."""
    loss_sum, n_tokens = torch.zeros(len(rows)), torch.zeros(len(rows))
    # Similar lengths together means little padding. No DataLoader here: starting one draws a
    # random number, which would change the order of the training batches.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    was_training = model.training
    model.eval()
    for start in range(0, len(rows), batch_size):
        idx = order[start : start + batch_size]
        batch = utils._collate([rows[i] for i in idx], pad_id).to(model.device)
        out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        logits = out.logits[:, :-1].float()  # (B, T-1, V): the same shift as compute_loss
        labels = batch.labels[:, 1:]  # (B, T-1)
        token_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=utils.IGNORE_INDEX, reduction="none"
        ).view(labels.shape)  # (B, T-1), 0 where the label is -100
        loss_sum[idx] = token_loss.sum(dim=1).cpu()
        n_tokens[idx] = (labels != utils.IGNORE_INDEX).sum(dim=1).float().cpu()
    model.train(was_training)
    return loss_sum, n_tokens


def summarize(loss_sum, n_tokens):
    groups = [loss_sum[i : i + 4].sum() / n_tokens[i : i + 4].sum() for i in range(0, len(loss_sum), 4)]
    return {
        "test_loss": (loss_sum.sum() / n_tokens.sum()).item(),
        "test_loss_mean4": torch.stack(groups).mean().item(),
        "row_loss": [round(x, 5) for x in (loss_sum / n_tokens).tolist()],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=int, required=True)
    parser.add_argument("--change")
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("run_dir")
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.change:
        sys.path.insert(0, str(HERE / "01-sft"))
        import changes

        getattr(changes, args.change)()

    os.makedirs(args.run_dir, exist_ok=True)
    out_file = open(f"{args.run_dir}/test_loss.jsonl", "w")
    model = rows = pad_id = None

    def check(step):
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        result = {"_step": step, "train_peak_gib": round(peak, 3), **summarize(*score_rows(model, rows, pad_id))}
        out_file.write(json.dumps(result) + "\n")
        out_file.flush()
        print(f"[test loss] step {step}: {result['test_loss']:.4f}  (mean of 4s {result['test_loss_mean4']:.4f})")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    # 1. When his script loads the model, keep a reference to it.
    original_load_model = utils.load_model

    def load_model(cfg, device):
        nonlocal model
        model, tokenizer = original_load_model(cfg, device)
        return model, tokenizer

    # 2. When it builds the training data, encode the test rows too, and score the untrained model.
    original_create_dataloader = utils.create_dataloader

    def create_dataloader(cfg, tokenizer):
        nonlocal rows, pad_id
        dataloader = original_create_dataloader(cfg, tokenizer)
        rows, pad_id = encode_test_rows(cfg, tokenizer), tokenizer.pad_token_id
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[test loss] trainable parameters: {trainable:,}")
        check(step=0)
        return dataloader

    utils.load_model, utils.create_dataloader = load_model, create_dataloader

    # 3. His loop calls wandb.log right after each optimizer step, so that's where we check.
    original_init = wandb.init

    def init(*init_args, **init_kwargs):
        run = original_init(*init_args, **init_kwargs)
        original_log = wandb.log

        def log(data, step=None, **kw):
            result = original_log(data, step=step, **kw)
            if step % args.every == 0:
                check(step)
            if step == args.stop_after:
                raise SystemExit(0)
            return result

        wandb.log = log
        return run

    wandb.init = init

    # The rest is the normal logged run.
    sys.argv = ["run_logged.py", args.run_dir, *args.rest]
    runpy.run_path(str(HERE / "run_logged.py"), run_name="__main__")


if __name__ == "__main__":
    main()
