# Part 1: supervised fine-tuning

Write-up: [Five lessons from 15 small SFT runs](https://alibuildsai.github.io/posts/five-lessons-sft/)

The setup is the example from [chapter 4](https://rlhfbook.com/c/04-instruction-tuning) of the RLHF Book: OLMo-2 1B on No Robots. The untrained model has a test loss of 2.135.

## Results

| Run | What changed | Lesson | GPU | Hours | Best test loss (step) | Final test loss |
|---|---|---|---|---|---|---|
| [bf16_lr5e-6](results/bf16_lr5e-6) | Nathan's config, unchanged | 1, 2 | A10 | 1.26 | 2.073 (888) | 2.073 |
| [fp32_lr5e-6](results/fp32_lr5e-6) | fp32 weights and math | 1, 2 | L40S | 1.67 | 2.036 (296) | 2.047 |
| [mixed_precision](results/mixed_precision) | fp32 weights, bf16 math, first epoch only | 1 | L40S | 0.21 | 2.036 (296) | 2.036 |
| [bf16_lr5e-5](results/bf16_lr5e-5) | Learning rate 5e-5 | 1 | A10 | 1.23 | 2.041 (296) | 2.057 |
| [baseline_one_epoch](results/baseline_one_epoch) | Baseline: learning rate 5e-5, one epoch | 3, 4, 5 | A10 | 0.42 | 2.041 (259) | 2.041 |
| [rows1184_steps111](results/rows1184_steps111) | 1,184 rows, 3 times | 3 | A10 | 0.15 | 2.058 (37) | 2.071 |
| [rows1184_steps296](results/rows1184_steps296) | 1,184 rows, 8 times | 3 | A10 | 0.41 | 2.059 (37) | 2.332 |
| [rows3552_steps111](results/rows3552_steps111) | 3,552 rows, once | 3 | A10 | 0.15 | 2.050 (111) | 2.050 |
| [lora_lr1e-4](results/lora_lr1e-4) | LoRA, learning rate 1e-4 | 4 | A10 | 0.48 | 2.045 (296) | 2.045 |
| [lora_lr3e-4](results/lora_lr3e-4) | LoRA, learning rate 3e-4 | 4 | A10 | 0.48 | 2.042 (296) | 2.042 |
| [lora_lr1e-3](results/lora_lr1e-3) | LoRA, learning rate 1e-3 | 4 | A10 | 0.48 | 2.044 (296) | 2.044 |
| [no_prompt_mask](results/no_prompt_mask) | Train on the prompt too | 5 | A10 | 0.41 | 2.043 (296) | 2.043 |

That's 12 runs. The other 3, in [results/first_runs](results/first_runs), are earlier runs of the three-epoch settings, without the test loss. One of them, `fp32_lr5e-6`, was stopped by the cloud provider at step 877 of 888.

Each folder has `metrics.jsonl` (training loss per step), `test_loss.jsonl` (test loss, also for every row) and `samples.txt` (the model's answers during training).

## Run one yourself

From the main folder, after `./setup.sh`:

```bash
uvx modal run --detach modal_run.py --name lora_lr3e-4 --test-every 37 --change lora \
    --module instruction_tuning.train --config 01-sft/configs/lora_lr3e-4.yaml
uvx modal volume get rlhf-study runs/lora_lr3e-4 runs/
```

Options for each run, added to `--test-every 37 --module instruction_tuning.train`:

| Run | Options |
|---|---|
| bf16_lr5e-6 | `--config instruction_tuning/configs/sft_olmo2_1b.yaml` |
| fp32_lr5e-6 | `--gpu L40S --config 01-sft/configs/fp32_lr5e-6.yaml` |
| mixed_precision | `--gpu L40S --change mixed_precision --stop-after 296 --config 01-sft/configs/fp32_lr5e-6.yaml` |
| bf16_lr5e-5 | `--config 01-sft/configs/bf16_lr5e-5.yaml` |
| baseline_one_epoch | `--config 01-sft/configs/baseline_one_epoch.yaml` |
| rows1184_steps111 | `--config 01-sft/configs/rows1184_steps111.yaml` |
| rows1184_steps296 | `--config 01-sft/configs/rows1184_steps296.yaml` |
| rows3552_steps111 | `--config 01-sft/configs/rows3552_steps111.yaml` |
| lora_lr1e-4 | `--change lora --config 01-sft/configs/lora_lr1e-4.yaml` |
| lora_lr3e-4 | `--change lora --config 01-sft/configs/lora_lr3e-4.yaml` |
| lora_lr1e-3 | `--change lora --config 01-sft/configs/lora_lr1e-3.yaml` |
| no_prompt_mask | `--change no_prompt_mask --config 01-sft/configs/baseline_one_epoch.yaml` |

To check your setup for a few cents, use `01-sft/configs/smoke.yaml` with `--test-every 1`: 64 rows and 2 steps.

## Draw the figures

```bash
uv run --project rlhf-book/code --extra diagnostics python 01-sft/make_figures.py
```
