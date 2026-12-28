"""The code change behind each setting.

Each function swaps one or two functions in Nathan's train.py for a changed version. His files stay as they are.
modal_run.py picks them by name.
"""
import functools

import torch

import rejection_sampling.train as rs
from rejection_sampling.utils import answers_match, extract_gsm8k_answer, seed_everything


# --- No training at all: how good was the model before we touched it? ---
def no_training():
    rs.sft = lambda *args, **kwargs: None


# --- Another seed: new random picks and a new batch order, but the SAME rollouts. ---
# Changing `seed` in the config would not do: it is part of the cache key, so all 8,000 answers would be made again.
def another_seed(seed):
    original_select, original_sft = rs.select, rs.sft

    def select(records, cfg):
        return original_select(records, cfg.model_copy(update={"seed": seed}))

    def sft(*args, **kwargs):
        seed_everything(seed)  # everything random after this point changes: here, the order of the batches
        return original_sft(*args, **kwargs)

    rs.select, rs.sft = select, sft


def seed1():
    another_seed(1)


def seed2():
    another_seed(2)


# --- Other judges, same selection rule. ---
def change_rewards(new_rewards):
    original = rs.select

    def select(records, cfg):
        return original([{**record, "rewards": new_rewards(record)} for record in records], cfg)

    rs.select = select


def perfect_judge():
    """1 for a right answer, 0 for a wrong one. The best judge there could be on this task."""
    change_rewards(lambda r: [float(answers_match(extract_gsm8k_answer(c), r["answer"])) for c in r["completions"]])


def upside_down():
    """Turn the judge upside down: "top per prompt" now keeps the answer it likes least."""
    change_rewards(lambda r: [-reward for reward in r["rewards"]])


# --- fp32 weights with bf16 math: small updates are no longer lost to rounding. ---
def fp32_weights():
    original_load, original_evaluate = rs.load_model, rs.evaluate

    def load_model(*args, **kwargs):
        model, tokenizer = original_load(*args, **kwargs)
        model.float()  # the checkpoint is stored in bf16, so nothing is lost
        forward = model.forward

        @functools.wraps(forward)
        def autocast_forward(*a, **kw):
            with torch.autocast(model.device.type, dtype=torch.bfloat16):
                return forward(*a, **kw)

        model.forward = autocast_forward
        return model, tokenizer

    def evaluate(cfg, model, *args):
        return original_evaluate(cfg, model.to(torch.bfloat16), *args)  # test it in bf16, like every other run

    rs.load_model, rs.evaluate = load_model, evaluate
