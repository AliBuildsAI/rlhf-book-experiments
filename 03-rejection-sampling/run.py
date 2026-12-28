"""Run Nathan's rejection_sampling/train.py, save its metrics, and test the model on ALL test questions.

    python run.py <run_dir> --config <file> [--change seed1] [--test-questions 64]

--change takes one name from changes.py, or several with commas: --change perfect_judge,seed1

modal_run.py calls this. Start it in the folder that holds the rollouts (the 8 written and scored answers per
question): his config looks for them in ./rejection_sampling/output.

His training is untouched. Two settings of the TEST change, because 200 questions are too few to compare runs:
    max_test_samples  200 -> all 1,319
    eval_batch_size     8 -> 64, only to make that affordable

Writes to <run_dir>:
    metrics.jsonl   every wandb.log call
    picked.json     which of the 8 answers it trained on, for every training question
    test.json       for every test question: the right number, the model's number, whether they match, the length
    answers.jsonl   the full text of the test answers (too large for this repo, so it is not in results/)
    summary.json    time, memory, and how many weights moved
"""
import argparse
import json
import os
import time

import torch
import wandb

import changes
import rejection_sampling.train as rs
from rejection_sampling.config import load_config
from rejection_sampling.preprocess import rollouts_path

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--config", required=True)
parser.add_argument("--change", default="")
parser.add_argument("--test-questions", type=int, default=0, help="0 = all of them")
args = parser.parse_args()
os.makedirs(args.run_dir, exist_ok=True)

cfg = load_config(args.config)
cfg.data.max_test_samples = args.test_questions or None
cfg.eval_batch_size = 64
if not rollouts_path(cfg).exists():  # his script would now make them itself, once per run
    raise SystemExit(f"No rollouts at {rollouts_path(cfg).absolute()}. Make them first: see modal_run.py")
for name in filter(None, args.change.split(",")):
    getattr(changes, name)()

start, summary = time.time(), {}


def write_json(name, data):
    with open(f"{args.run_dir}/{name}", "w") as file:
        json.dump(data, file)


# ------------------------------------------------------------------ 1. keep every logged number
metrics_file = open(f"{args.run_dir}/metrics.jsonl", "w")
original_init = wandb.init


def init_and_hook(*init_args, **init_kwargs):
    run = original_init(mode="disabled")
    original_log = wandb.log  # wandb.init() has just replaced wandb.log, so hook it now

    def log(data, **kwargs):
        row = {k: v.item() if hasattr(v, "item") else v for k, v in data.items()}
        metrics_file.write(json.dumps({"_time": round(time.time() - start, 2), **row}) + "\n")
        metrics_file.flush()
        return original_log(data, **kwargs)

    wandb.log = log
    return run


wandb.init = init_and_hook

# ------------------------------------------------------------------ 2. keep which answers it trains on
original_select = rs.select


def select(records, cfg):
    pairs = original_select(records, cfg)
    written = {record["question"]: record["completions"] for record in records}
    write_json("picked.json", [written[question].index(completion) for question, completion in pairs])
    return pairs


# ------------------------------------------------------------------ 3. time the training, and see how far the weights moved
original_sft = rs.sft


def sft(cfg, model, *rest, **kwargs):
    before = [p.detach().cpu().clone() for p in model.parameters()]
    began = time.time()
    original_sft(cfg, model, *rest, **kwargs)
    summary["sft_seconds"] = round(time.time() - began)
    if torch.cuda.is_available():
        summary["sft_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    total = moved = moved_bf16 = change = size = 0
    for old, p in zip(before, model.parameters()):
        new = p.detach().cpu()
        total += new.numel()
        moved += (new != old).sum().item()
        moved_bf16 += (new.bfloat16() != old.bfloat16()).sum().item()  # what is left after rounding
        change += (new.double() - old.double()).square().sum().item()
        size += old.double().square().sum().item()
    summary["weights_moved_percent"] = round(100 * moved / total, 2)
    summary["weights_moved_percent_in_bf16"] = round(100 * moved_bf16 / total, 2)
    summary["change_over_size"] = (change / size) ** 0.5


# ------------------------------------------------------------------ 4. keep every test answer
original_evaluate, original_extract, original_match = rs.evaluate, rs.extract_gsm8k_answer, rs.answers_match


def evaluate(cfg, model, tokenizer, console):
    texts, rows = [], []

    def extract(text):
        texts.append(text)
        return original_extract(text)

    def match(predicted, gold):
        rows.append({"gold": gold, "predicted": predicted, "correct": original_match(predicted, gold)})
        return rows[-1]["correct"]

    rs.extract_gsm8k_answer, rs.answers_match = extract, match
    began = time.time()
    accuracy = original_evaluate(cfg, model, tokenizer, console)
    summary["test_seconds"] = round(time.time() - began)
    lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    write_json("test.json", {**{key: [row[key] for row in rows] for key in ("gold", "predicted", "correct")}, "tokens": lengths})
    with open(f"{args.run_dir}/answers.jsonl", "w") as file:
        file.writelines(json.dumps(text) + "\n" for text in texts)
    return accuracy


rs.select, rs.sft, rs.evaluate = select, sft, evaluate
rs.print_model_info = lambda *args: None  # it prints every layer
rs.main(cfg)

summary["total_seconds"] = round(time.time() - start)
with open(f"{args.run_dir}/summary.json", "w") as file:
    json.dump(summary, file)
print(summary)
