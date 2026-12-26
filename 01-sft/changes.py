"""The code changes behind the SFT experiments (RLHF Book, chapter 4).

Each function swaps ONE piece of Nathan's utils.py for a changed version. His files stay as they are.
Pick one with --change, for example:  modal_run.py ... --change lora
"""
import math

import torch
import torch.nn as nn

import instruction_tuning.utils as utils


# --- Mixed precision: fp32 weights, bf16 math. Use it with bf16: false in the config. ---
def mixed_precision():
    original = utils.compute_loss

    def compute_loss(model, batch):
        with torch.autocast(batch.input_ids.device.type, dtype=torch.bfloat16):
            return original(model, batch)

    utils.compute_loss = compute_loss


# --- No prompt mask: every real token is a target, the user's words too. ---
def no_prompt_mask():
    original = utils._encode_batch

    def _encode_batch(batch, tokenizer, max_length):
        out = original(batch, tokenizer, max_length)
        out["labels"] = [list(ids) for ids in out["input_ids"]]  # was: -100 on the prompt
        return out

    utils._encode_batch = _encode_batch


# --- LoRA: freeze the model, train a small low-rank update next to each linear layer. ---
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base  # W: (d_out, d_in), frozen
        # Created on the GPU, so the CPU random state (which shuffles the data) is not touched.
        device = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=device))  # (r, d_in), fp32
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=device))  # (d_out, r), fp32
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):  # x: (B, T, d_in)
        update = (x.to(self.A.dtype) @ self.A.T) @ self.B.T  # (B, T, r), then (B, T, d_out)
        return self.base(x) + (self.scale * update).to(x.dtype)


def add_lora(model, r, alpha):
    model.requires_grad_(False)  # freeze everything
    for block in model.model.layers:
        for parent in (block.self_attn, block.mlp):
            for name, layer in list(parent.named_children()):
                if isinstance(layer, nn.Linear):
                    setattr(parent, name, LoRALinear(layer, r, alpha))  # A and B are trainable


def lora(r=16, alpha=32):
    original = utils.load_model

    def load_model(cfg, device):
        model, tokenizer = original(cfg, device)
        add_lora(model, r, alpha)
        return model, tokenizer

    utils.load_model = load_model


@torch.no_grad()
def merge_lora(model):
    """Fold every update into its frozen weight, so the model is a normal model again."""
    for block in model.model.layers:
        for parent in (block.self_attn, block.mlp):
            for name, layer in list(parent.named_children()):
                if isinstance(layer, LoRALinear):
                    layer.base.weight += layer.scale * (layer.B @ layer.A).to(layer.base.weight.dtype)
                    setattr(parent, name, layer.base)
