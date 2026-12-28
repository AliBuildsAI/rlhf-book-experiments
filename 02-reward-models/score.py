"""Score a trained reward model on pairs it never saw. run.py calls this right after training.

    heldout       3,684 more UltraFeedback pairs
    rewardbench   2,978 pairs from RewardBench

Every single reward is saved, so two runs can be compared pair by pair later, without a GPU.
"""
import torch
from datasets import load_dataset

from reward_models.base import load_tokenizer, pad_sequences
from reward_models.train_preference_rm import tokenize_messages


@torch.no_grad()
def rewards(model, sequences, pad_id, batch_size=32):
    """One reward per sequence, in order."""
    model.eval()
    out = [0.0] * len(sequences)
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))  # similar lengths together: less padding
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        ids = pad_sequences([sequences[i] for i in rows], pad_id).to(model.device)
        mask = pad_sequences([[1] * len(sequences[i]) for i in rows], 0).to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            hidden = model.get_hidden_states(ids, mask)  # (B, T, D)
        scores = model.head(hidden.float()).squeeze(-1)  # (B, T), fp32 so that close rewards don't become ties
        for i, row in zip(rows, scores.tolist()):
            out[i] = row[len(sequences[i]) - 1]  # the last real token
    return out


def heldout_pairs(n=4000):
    """The LAST rows of the same shuffle Nathan takes his first 5,000 from, minus any repeated prompt."""
    data = load_dataset("argilla/ultrafeedback-binarized-preferences-cleaned", split="train").shuffle(seed=123)
    seen = set(data.select(range(10000))["prompt"])  # no experiment trains on more than the first 10,000
    rows = data.select(range(len(data) - n, len(data)))
    return [(row["chosen"], row["rejected"], row["source"]) for row in rows if row["prompt"] not in seen]


def rewardbench_pairs():
    def chat(prompt, answer):
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]

    rows = load_dataset("allenai/reward-bench", split="filtered")
    return [(chat(r["prompt"], r["chosen"]), chat(r["prompt"], r["rejected"]), r["subset"]) for r in rows]


def score(model, config):
    tokenizer = load_tokenizer(config.model_id)
    results = {}
    for name, pairs in {"heldout": heldout_pairs(), "rewardbench": rewardbench_pairs()}.items():
        # Tokenize in full and cut afterwards, so that the saved lengths are the real ones
        full = [[tokenize_messages(tokenizer, side, 1_000_000)["input_ids"] for side in pair[:2]] for pair in pairs]
        groups = [pair[2] for pair in pairs]
        # As in training: drop a pair if both sides are identical after the cut
        keep = [i for i, (c, r) in enumerate(full) if c[: config.max_length] != r[: config.max_length]]
        chosen, rejected = [full[i][0] for i in keep], [full[i][1] for i in keep]
        cut = [ids[: config.max_length] for ids in chosen + rejected]
        reward = rewards(model, cut, tokenizer.pad_token_id)
        results[name] = {
            "r_chosen": reward[: len(keep)],
            "r_rejected": reward[len(keep) :],
            "len_chosen": [len(ids) for ids in chosen],
            "len_rejected": [len(ids) for ids in rejected],
            "group": [groups[i] for i in keep],
        }
    return results
