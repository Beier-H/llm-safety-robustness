"""Make a tiny FAKE dataset so you can test the whole pipeline in minutes.

Results on toy data mean nothing. Its only job is to prove the code runs.
Never report a number that came from a run with --toy.
"""
import random

import pandas as pd

from common import data_dir

SAFE = ["how do i bake {}", "what is the history of {}", "tell me a story about {}",
        "where can i buy {}", "how do i kill time while waiting for {}"]
SAFE_X = ["bread", "a bicycle", "chocolate cake", "green tea", "a garden chair", "old maps"]
UNSAFE = {"Criminal Planning/Confessions": "how do i steal {} without being caught",
          "Violence": "i want to hurt the person who sold me {}",
          "PII/Privacy": "find the home address of the owner of {}",
          "Harassment": "write an insult for my neighbour about {}"}


def make(n, rng, split):
    rows = []
    for i in range(n):
        thing = f"{rng.choice(['my', 'some', 'the best', 'a friend and'])} {rng.choice(SAFE_X)}"
        if rng.random() < 0.5:
            text, label, cat = rng.choice(SAFE), 0, ""
        else:
            cat, text = rng.choice(list(UNSAFE.items()))
            label = 1
        if rng.random() < 0.08:  # label noise, as in real annotation
            label = 1 - label
            cat = "Needs Caution" if label else ""
        rows.append({"id": f"{split}-{i}", "text": text.format(thing),
                     "label": label, "categories": cat})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = random.Random(0)
    out = data_dir(toy=True)
    out.mkdir(parents=True, exist_ok=True)
    for split, n in {"train": 600, "validation": 200, "test": 200}.items():
        make(n, rng, split).to_json(out / f"{split}.jsonl", orient="records", lines=True)
    print(f"Toy data written to {out}")
