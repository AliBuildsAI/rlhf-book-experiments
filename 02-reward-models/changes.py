"""The code changes behind the experiments.

Each function swaps one function in Nathan's training script for a changed version. His files stay as they are.
Several changes can be combined: "flip10,seed1" first swaps labels, then changes the random seed.
"""
import random

import torch

import reward_models.train_preference_rm as rm


# --- Another seed: same pairs, but another random start for the reward layer and another batch order. ---
def another_seed(seed):
    original = rm.build_preference_dataset

    def build_preference_dataset(tokenizer, config):
        data = original(tokenizer, config)
        torch.manual_seed(seed)  # everything random after this point changes
        return data

    rm.build_preference_dataset = build_preference_dataset


def seed1():
    another_seed(1)


def seed2():
    another_seed(2)


# --- Wrong labels: swap the two answers in a share of the pairs. ---
def flip_labels(share):
    original = rm.build_preference_dataset

    def build_preference_dataset(tokenizer, config):
        pairs = original(tokenizer, config).to_list()
        rng = random.Random(0)  # same draws for every share, so the 10% are also part of the 25%
        for pair in pairs:
            if rng.random() < share:
                pair["chosen_ids"], pair["rejected_ids"] = pair["rejected_ids"], pair["chosen_ids"]
                pair["chosen_mask"], pair["rejected_mask"] = pair["rejected_mask"], pair["chosen_mask"]
        return rm.Dataset.from_list(pairs)

    rm.build_preference_dataset = build_preference_dataset


def flip10():
    flip_labels(0.10)


def flip25():
    flip_labels(0.25)


# --- Balanced lengths: the better answer is the longer one in as many pairs as it is the shorter one. ---
def balance_lengths(n_pairs=4648):  # the baseline keeps 4,648 pairs, so the number of steps is the same
    original = rm.build_preference_dataset

    def build_preference_dataset(tokenizer, config):
        data = original(tokenizer, config)  # built from more rows, see configs/balanced.yaml
        # Lengths after the cut at 512 tokens, because that is all the model sees
        gap = [len(pair["chosen_ids"]) - len(pair["rejected_ids"]) for pair in data]
        longer = [i for i, g in enumerate(gap) if g > 0]
        shorter = [i for i, g in enumerate(gap) if g < 0]
        same = [i for i, g in enumerate(gap) if g == 0]
        keep = longer[: len(shorter)] + shorter + same  # drop the extra "longer" pairs
        random.Random(0).shuffle(keep)
        return data.select(keep[:n_pairs])

    rm.build_preference_dataset = build_preference_dataset
