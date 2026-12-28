"""Write answers, train and test on Modal, several runs at once.

    uvx modal run 03-rejection-sampling/modal_run.py::download                                       # 0. once: fetch the models, no GPU
    uvx modal run --detach 03-rejection-sampling/modal_run.py --names rollouts                       # 1. once: write and score the answers
    uvx modal run --detach 03-rejection-sampling/modal_run.py --names judge,judge_seed1,judge_seed2  # 2. then train and test

Each name is one line below. Step 1 must be finished before step 2 starts. The names that start with "small_" need
small_rollouts. The names with "fp32" need more memory: add --gpu L40S. Then download the results:

    uvx modal volume get rlhf-study rejection_sampling/judge runs/

Run ./setup.sh once first. It downloads Nathan's code.
"""
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
CODE = HERE.parent / "rlhf-book" / "code"
NATHAN = "/work/code/rejection_sampling/configs"  # his configs, unchanged
OURS = "/work/03-rejection-sampling/configs"
TOP, RANDOM = f"{NATHAN}/top_per_prompt.yaml", f"{NATHAN}/random_per_prompt.yaml"
SMALL_TOP, SMALL_RANDOM = f"{OURS}/small_writer_top.yaml", f"{OURS}/small_writer_random.yaml"  # Qwen3 0.6B

# Let the model write 8 answers per training question, and let the judge score them. name: config
ROLLOUTS = {"rollouts": TOP, "small_rollouts": SMALL_TOP, "smoke_rollouts": f"{OURS}/smoke.yaml"}

# Pick, train and test. name: (config, changes from changes.py)
SETTINGS = {
    "judge": (TOP, ""),
    "random": (RANDOM, ""),
    "perfect_judge": (TOP, "perfect_judge"),
    "upside_down": (TOP, "upside_down"),
    "judge_fp32": (TOP, "fp32_weights"),
    "random_fp32": (RANDOM, "fp32_weights"),
    "small_judge": (SMALL_TOP, ""),
    "small_random": (SMALL_RANDOM, ""),
    "small_perfect_judge": (SMALL_TOP, "perfect_judge"),
    "small_upside_down": (SMALL_TOP, "upside_down"),
}
RUNS = dict(SETTINGS)
for name, (config, change) in SETTINGS.items():
    for seed in ("seed1", "seed2"):
        RUNS[f"{name}_{seed}"] = (config, f"{change},{seed}".strip(","))
RUNS |= {
    "untrained": (TOP, "no_training"),
    "small_untrained": (SMALL_TOP, "no_training"),
    "smoke": (f"{OURS}/smoke.yaml", ""),  # a quick test of the setup, after smoke_rollouts
}

# Best-of-N on test questions, no training. name: (questions, N)
BEST_OF_N = {"best_of_n": (200, 64), "smoke_best_of_n": (4, 8)}

app = modal.App("rlhf-rejection-sampling")
volume = modal.Volume.from_name("rlhf-study", create_if_missing=True, version=2)  # models, datasets and results
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .uv_sync(str(CODE))
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled", "COLUMNS": "110"})
    # Without this, the memory freed while writing long answers fills up the GPU, and PyTorch keeps stopping to
    # clean up. It changes the speed, not the results.
    .env({"PYTORCH_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(CODE, "/work/code", ignore=[".venv", "**/__pycache__", "images", "outputs", "rejection_sampling/output"])
    .add_local_dir(HERE, "/work/03-rejection-sampling", ignore=["**/__pycache__", "results", "figures", "*.md"])
)


@app.function(image=image, gpu="A10", cpu=2, memory=16 * 1024, timeout=6 * 60 * 60, volumes={"/vol": volume})
def run(name: str, extra: list[str]):
    folder = "/vol/rejection_sampling"  # his configs write to ./rejection_sampling/output, so every run starts in /vol
    if name in ROLLOUTS:
        script = ["write_rollouts.py", f"{folder}/{name}", "--config", ROLLOUTS[name]]
    elif name in BEST_OF_N:
        questions, n = BEST_OF_N[name]
        script = ["best_of_n.py", f"{folder}/{name}", "--questions", str(questions), "--n", str(n)]
    else:
        config, change = RUNS[name]
        script = ["run.py", f"{folder}/{name}", "--config", config, "--change", change]
    subprocess.run(
        ["python", f"/work/03-rejection-sampling/{script[0]}", *script[1:], *extra],
        cwd="/vol",
        env={**os.environ, "PYTHONPATH": "/work/code:/work/03-rejection-sampling"},
        check=True,
    )
    volume.commit()


@app.function(image=image, cpu=2, memory=4 * 1024, timeout=60 * 60, volumes={"/vol": volume})
def download():
    """Fetch the models and GSM8K on a cheap machine without a GPU. The judge alone is 14 GB."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    for model in ("nvidia/AceMath-7B-RM", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base"):
        print(model, snapshot_download(model, ignore_patterns=["*.png"]))
    print(load_dataset("openai/gsm8k", "main"))
    volume.commit()


@app.local_entrypoint()
def main(names: str, gpu: str = "A10", extra: str = ""):
    # extra is passed on to the script, for example --extra "--test-questions 64"
    calls = {name: run.with_options(gpu=gpu).spawn(name, extra.split()) for name in names.split(",")}
    for name, call in calls.items():
        try:
            call.get()
            print(f"{name} is done. Download it with:  uvx modal volume get rlhf-study rejection_sampling/{name} runs/")
        except Exception as error:  # keep waiting for the others
            print(f"{name} FAILED: {error}")
