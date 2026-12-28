"""Best-of-N on TEST questions, with a large N. Nothing is trained here.

    python best_of_n.py <run_dir> --questions 200 --n 64 [--preference-model model.pt]

modal_run.py calls this. Nathan's functions write and score the answers. This script only swaps in test questions,
a larger N, and larger batches. The answers are scored by one or two reward models:
    judge        nvidia/AceMath-7B-RM, a 7B judge of math solutions (the one from his configs)
    preference   my 0.6B preference reward model from part 2, if you pass its weights

Writes to <run_dir>:
    scores.json    one list of N per question: the model's numbers, whether they are right, and the scores
    answers.jsonl  the full texts (too large for this repo, so it is not in results/)
"""
import argparse
import json
import os
import time

import torch
from rich.console import Console

import reward_models.train_preference_rm as rm
from reward_models.base import load_tokenizer, pad_sequences
from rejection_sampling import preprocess
from rejection_sampling.config import load_config
from rejection_sampling.utils import answers_match, extract_gsm8k_answer, free_memory, load_model, resolve_device, seed_everything

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--config", default="/work/code/rejection_sampling/configs/top_per_prompt.yaml")
parser.add_argument("--questions", type=int, default=200)
parser.add_argument("--n", type=int, default=64)
parser.add_argument("--rows-per-batch", type=int, default=128, help="answers written at the same time")
parser.add_argument("--score-batch-size", type=int, default=4)
parser.add_argument("--preference-model", help="weights of a PreferenceRewardModel on Qwen3 0.6B Base")
args = parser.parse_args()
os.makedirs(args.run_dir, exist_ok=True)
start, console = time.time(), Console()

cfg = load_config(args.config)
seed_everything(cfg.seed)
device = resolve_device(0, cfg.device)

# ------------------------------------------------------------------ 1. write N answers per test question
cfg.data.train_split, cfg.data.max_train_samples = "test", args.questions  # his loader reads "train_split"
prompts = preprocess.load_gsm8k_prompts(cfg)
cfg.num_completions_per_prompt = min(args.n, 32)  # at most 32 at a time, then again until we have n
cfg.rollout_batch_size = max(1, args.rows_per_batch // cfg.num_completions_per_prompt)
model, tokenizer = load_model(cfg.model_name, device, gradient_checkpointing=False)
answers = [[] for _ in prompts]
while len(answers[0]) < args.n:
    for row, new in zip(answers, preprocess.generate_completions(model, tokenizer, prompts, cfg, console), strict=True):
        row.extend(new)
answers = [row[: args.n] for row in answers]
with open(f"{args.run_dir}/answers.jsonl", "w") as file:  # save them now, so that a crash while scoring doesn't lose them
    file.writelines(json.dumps({"question": p["question"], "completions": row}) + "\n" for p, row in zip(prompts, answers))
predicted = [[extract_gsm8k_answer(text) for text in row] for row in answers]
gold = [p["gold"] for p in prompts]
out = {"gold": gold, "predicted": predicted, "correct": [[answers_match(p, g) for p in row] for row, g in zip(predicted, gold)]}
del model
free_memory()

# ------------------------------------------------------------------ 2. the judge, with Nathan's function
cfg.num_completions_per_prompt, cfg.score_batch_size = args.n, args.score_batch_size
judge, judge_tokenizer = preprocess.load_reward_model(cfg, device)
out["judge"] = preprocess.score_rollouts(judge, judge_tokenizer, prompts, answers, cfg, console)
del judge
free_memory()


# ------------------------------------------------------------------ 3. the reward model from part 2
@torch.no_grad()
def score(model, sequences, pad_id, batch_size=32):
    """The reward at the last token of every sequence."""
    scores = [0.0] * len(sequences)
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    for begin in range(0, len(order), batch_size):
        rows = order[begin : begin + batch_size]
        ids = pad_sequences([sequences[i] for i in rows], pad_id).to(device)
        mask = pad_sequences([[1] * len(sequences[i]) for i in rows], 0).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            hidden = model.get_hidden_states(ids, mask)  # (batch, tokens, hidden size)
        rewards = model.head(hidden.float())[:, :, 0].cpu()  # (batch, tokens)
        for i, row in zip(rows, rewards):
            scores[i] = row[len(sequences[i]) - 1].item()
    return scores


if args.preference_model:
    tokenizer = load_tokenizer("Qwen/Qwen3-0.6B-Base")
    chats = [[{"role": "user", "content": p["question"]}, {"role": "assistant", "content": a}] for p, row in zip(prompts, answers) for a in row]
    sequences = [rm.tokenize_messages(tokenizer, chat, 2048)["input_ids"] for chat in chats]
    model = rm.PreferenceRewardModel("Qwen/Qwen3-0.6B-Base", device=str(device))
    model.load_state_dict(torch.load(args.preference_model, map_location=device))
    model.to(device).eval()  # his class only puts the backbone on the GPU
    flat = score(model, sequences, tokenizer.pad_token_id)
    out["preference"] = [flat[i : i + args.n] for i in range(0, len(flat), args.n)]

with open(f"{args.run_dir}/scores.json", "w") as file:
    json.dump(out, file)
print(f"Done in {time.time() - start:.0f} seconds")
