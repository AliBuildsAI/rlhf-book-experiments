"""Train and score the reward models on Modal, several runs at once.

    uvx modal run --detach 02-reward-models/modal_run.py --names baseline
    uvx modal run --detach 02-reward-models/modal_run.py --names balanced,balanced_seed1,balanced_seed2

Each name is one line in RUNS below. Then download the results:

    uvx modal volume get rlhf-study runs/baseline runs/

Run ./setup.sh once first. It downloads Nathan's code.
"""
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
CODE = HERE.parent / "rlhf-book" / "code"
NATHAN = "reward_models/configs/preference_rm.yaml"  # his config, unchanged
OURS = "/work/02-reward-models/configs"

# name: (config, changes from changes.py)
SETTINGS = {
    "baseline": (NATHAN, ""),
    "balanced": (f"{OURS}/balanced.yaml", "balance_lengths"),
    "wrong_labels_10": (NATHAN, "flip10"),
    "wrong_labels_25": (NATHAN, "flip25"),
    "new_pairs": (f"{OURS}/new_pairs.yaml", ""),
    "smoke": (f"{OURS}/smoke.yaml", ""),  # a quick test of the setup
}
RUNS = dict(SETTINGS)
for name, (config, change) in SETTINGS.items():
    for seed in ("seed1", "seed2"):
        RUNS[f"{name}_{seed}"] = (config, f"{change},{seed}")

app = modal.App("rlhf-reward-models")
volume = modal.Volume.from_name("rlhf-study", create_if_missing=True, version=2)  # models, datasets and results
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .uv_sync(str(CODE))
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"})
    .add_local_dir(CODE, "/work/code", ignore=[".venv", "**/__pycache__", "images", "outputs"])
    .add_local_dir(HERE, "/work/02-reward-models", ignore=["**/__pycache__", "results", "figures", "*.md"])
)


@app.function(image=image, gpu="A10", cpu=2, memory=16 * 1024, timeout=3 * 60 * 60, volumes={"/vol": volume})
def train(name: str):
    config, change = RUNS[name]
    run_dir = f"/vol/runs/{name}"
    subprocess.run(
        ["python", "/work/02-reward-models/run.py", run_dir, "--config", config, "--change", change],
        cwd="/work/code",
        env={**os.environ, "PYTHONPATH": "/work/code:/work/02-reward-models"},
        check=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(names: str):
    calls = {name: train.spawn(name) for name in names.split(",")}
    for name, call in calls.items():
        try:
            call.get()
            print(f"{name} is done. Download it with:  uvx modal volume get rlhf-study runs/{name} runs/")
        except Exception as error:  # keep waiting for the others
            print(f"{name} FAILED: {error}")
