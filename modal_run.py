"""Run any of Nathan's training scripts on a Modal GPU.

    uvx modal run --detach modal_run.py --name bf16_lr5e-6 --test-every 37 \
        --module instruction_tuning.train --config instruction_tuning/configs/sft_olmo2_1b.yaml

Then download the results:   uvx modal volume get rlhf-study runs/bf16_lr5e-6 runs/

Run ./setup.sh once first. It downloads Nathan's code.

SFT only: add --test-every 37 to also measure the loss on the 500 unseen test rows. With it you can
add --change NAME (a function in 01-sft/changes.py) and --stop-after STEP.
"""
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
CODE = HERE / "rlhf-book" / "code"

app = modal.App("rlhf-study")

# Models, datasets and run logs live here, so the model is only downloaded once.
volume = modal.Volume.from_name("rlhf-study", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .uv_sync(str(CODE))  # uses our uv.lock: Nathan's repo ships none
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "COLUMNS": "110"})
    # Added at container start, so editing code or configs never rebuilds the image.
    .add_local_dir(CODE, "/work/code", ignore=[".venv", "**/__pycache__", "images", "outputs"])
    .add_local_dir(HERE / "01-sft" / "configs", "/work/01-sft/configs")
    .add_local_file(HERE / "run_logged.py", "/work/run_logged.py")
    .add_local_file(HERE / "run_with_test_loss.py", "/work/run_with_test_loss.py")
    .add_local_file(HERE / "01-sft" / "changes.py", "/work/01-sft/changes.py")
)

# Optional: if you use W&B, export WANDB_API_KEY on your Mac and it is passed along.
wandb_env = {"WANDB_MODE": "disabled"}
if os.environ.get("WANDB_API_KEY"):
    wandb_env = {"WANDB_API_KEY": os.environ["WANDB_API_KEY"], "WANDB_PROJECT": "rlhf-study"}


@app.function(
    image=image,
    gpu="A10",
    cpu=2,
    memory=16 * 1024,
    timeout=24 * 60 * 60,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_dict(wandb_env)],
)
def train(name: str, module: str, args: list[str], script: list[str]):
    run_dir = f"/vol/runs/{name}"
    os.makedirs(run_dir, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)

    # Print everything live, and keep a copy: Modal's free plan deletes logs after a day.
    process = subprocess.Popen(
        ["python", *script, run_dir, module, *args],
        cwd="/work/code",
        env={**os.environ, "PYTHONPATH": "/work/code", "WANDB_RUN_NAME": name},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    with open(f"{run_dir}/console.txt", "w") as console:
        for line in process.stdout:
            print(line, end="")
            console.write(line)
    volume.commit()
    if process.wait() != 0:
        raise RuntimeError(f"{module} failed, see the log above")


@app.local_entrypoint()
def main(
    name: str, module: str, config: str, gpu: str = "A10", test_every: int = 0, change: str = "", stop_after: int = 0
):
    # A config is either one of Nathan's (relative to rlhf-book/code) or one of ours (01-sft/...).
    config_path = f"/work/{config}" if config.startswith("01-") else config
    script = ["/work/run_logged.py"]
    if test_every:
        script = ["/work/run_with_test_loss.py", "--every", str(test_every), "--stop-after", str(stop_after)]
        script += ["--change", change] if change else []
    elif change or stop_after:
        raise SystemExit("--change and --stop-after need --test-every")
    train.with_options(gpu=gpu).remote(name, module, ["--config", config_path], script)
    print(f"\nDownload with:  uvx modal volume get rlhf-study runs/{name} runs/")
