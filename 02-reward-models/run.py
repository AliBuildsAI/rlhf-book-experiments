"""Train the preference reward model with Nathan's script, save its metrics, and score the finished model.

    python run.py <run_dir> --config <file> [--change flip10,seed1]

Writes metrics.jsonl (every wandb.log call), scores.json (every reward) and summary.json (time and memory).
"""
import argparse
import json
import os
import sys
import time

import torch
import wandb

import changes
import reward_models.train_preference_rm as rm
import score

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--config", required=True)
parser.add_argument("--change", default="")
args = parser.parse_args()
os.makedirs(args.run_dir, exist_ok=True)

for change in filter(None, args.change.split(",")):
    getattr(changes, change)()

metrics_file = open(f"{args.run_dir}/metrics.jsonl", "w")
original_init, original_train = wandb.init, rm.train_preference_rm


def init_and_hook(*init_args, **init_kwargs):
    run = original_init(*init_args, **init_kwargs)
    original_log = wandb.log  # wandb.init() has just replaced wandb.log, so hook it now

    def log(data, step=None, **kwargs):
        metrics_file.write(json.dumps({"_step": step, **data}) + "\n")
        metrics_file.flush()
        return original_log(data, step=step, **kwargs)

    wandb.log = log
    return run


def train_then_score(config):
    model = original_train(config)
    summary = {"train_seconds": round(time.time() - start), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    with open(f"{args.run_dir}/scores.json", "w") as file:
        json.dump(score.score(model, config), file)
    summary["total_seconds"] = round(time.time() - start)
    with open(f"{args.run_dir}/summary.json", "w") as file:
        json.dump(summary, file)
    print(summary)
    return model


start = time.time()
wandb.init = init_and_hook
rm.train_preference_rm = train_then_score
sys.argv = ["train_preference_rm", "--config", args.config]
rm.main()
