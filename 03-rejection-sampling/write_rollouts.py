"""Let the model write 8 answers to each training question, and let the judge score them. This is Nathan's
preprocess.py, unchanged. Then save a small copy without the texts, for the analysis.

    python write_rollouts.py <run_dir> --config <file>

modal_run.py calls this. His script writes the full answers to ./rejection_sampling/output/rollouts, and the
training runs read them there. <run_dir>/rollouts.json has one list of 8 per training question.
"""
import argparse
import json
import os

from rejection_sampling import preprocess
from rejection_sampling.config import load_config
from rejection_sampling.utils import answers_match, extract_gsm8k_answer

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--config", required=True)
args = parser.parse_args()

records = [json.loads(line) for line in open(preprocess.run(load_config(args.config)))]
predicted = [[extract_gsm8k_answer(text) for text in r["completions"]] for r in records]
small = {
    "gold": [r["answer"] for r in records],
    "predicted": predicted,
    "correct": [[answers_match(p, r["answer"]) for p in row] for r, row in zip(records, predicted)],
    "judge": [r["rewards"] for r in records],
}
os.makedirs(args.run_dir, exist_ok=True)
with open(f"{args.run_dir}/rollouts.json", "w") as file:
    json.dump(small, file)
