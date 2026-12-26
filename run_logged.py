"""Run one of Nathan's training modules unchanged, and also save every wandb.log call to a file.

    python run_logged.py <run_dir> <module> [module args...]

His scripts only report the loss through wandb. wandb.init() replaces wandb.log with the new
run's own method, so we wrap wandb.init and hook wandb.log right after it.
"""
import json
import os
import runpy
import sys

import wandb

run_dir, module, *args = sys.argv[1:]
os.makedirs(run_dir, exist_ok=True)
metrics_file = open(f"{run_dir}/metrics.jsonl", "w")
original_init = wandb.init
n_calls = 0


def init_and_hook(*init_args, **init_kwargs):
    run = original_init(*init_args, **init_kwargs)
    original_log = wandb.log

    def log(data, step=None, **kwargs):
        global n_calls
        n_calls += 1
        row = {"_step": step if step is not None else n_calls}
        for key, value in data.items():
            if hasattr(value, "item"):  # 0-d tensor -> float
                value = value.item()
            if isinstance(value, (int, float, str)):
                row[key] = value
        metrics_file.write(json.dumps(row) + "\n")
        metrics_file.flush()
        return original_log(data, step=step, **kwargs)

    wandb.log = log
    return run


wandb.init = init_and_hook
sys.argv = [module, *args]
runpy.run_module(module, run_name="__main__")
