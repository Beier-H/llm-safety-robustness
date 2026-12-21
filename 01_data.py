"""MODULE 1 - Download, clean, and look at the data.

Task: given a user's PROMPT, predict 1 (unsafe) or 0 (safe).
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
from huggingface_hub import hf_hub_download

from common import BLUE, SPLITS, data_dir, load_split, style

REPO = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
REVISION = "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c"  # pinned: same data for everyone
FILES = {"train": ["train.json", "refusals_train.json"],
         "validation": ["validation.json", "refusals_validation.json"],
         "test": ["test.json"]}


def download(split):
    rows = []
    for name in FILES[split]:
        path = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION)
        rows += json.loads(open(path, encoding="utf-8").read())
    return pd.DataFrame(rows)


def clean(raw, split):
    """Turn raw rows into one row per unique prompt, printing what we drop."""
    df = pd.DataFrame({
        "id": raw["id"],
        "text": raw["prompt"].fillna("").str.strip(),
        "label": (raw["prompt_label"] == "unsafe").astype(int),
        "categories": raw["violated_categories"].fillna(""),
        "redacted": raw["reconstruction_id_if_redacted"].notna(),
    })
    n0 = len(df)
    df = df[~df.redacted & (df.text != "") & (df.text != "REDACTED")]
    n1 = len(df)
    # "Hello " and "hello" are the same prompt for our purposes.
    df["key"] = df.text.str.lower().str.split().str.join(" ")
    # Same prompt labelled both safe and unsafe: we cannot know which is right.
    df = df[df.groupby("key").label.transform("nunique") == 1]
    n2 = len(df)
    df = df.drop_duplicates("key")
    print(f"{split:<10} raw {n0:>6} | -{n0 - n1} redacted/empty | "
          f"-{n1 - n2} conflicting labels | -{n2 - len(df)} duplicates | kept {len(df)}")
    return df


def main():
    parts = {s: clean(download(s), s) for s in SPLITS}

    # LEAKAGE CHECK: a prompt in both train and test lets the model score well
    # by memorising. Remove it from the split we learn from, never from test.
    in_test = parts["validation"].key.isin(parts["test"].key)
    parts["validation"] = parts["validation"][~in_test]
    held_out = set(parts["validation"].key) | set(parts["test"].key)
    in_held_out = parts["train"].key.isin(held_out)
    parts["train"] = parts["train"][~in_held_out]
    print(f"leakage: removed {in_test.sum()} from validation, {in_held_out.sum()} from train")

    out = data_dir()
    out.mkdir(parents=True, exist_ok=True)
    for split, df in parts.items():
        df[["id", "text", "label", "categories"]].to_json(
            out / f"{split}.jsonl", orient="records", lines=True)

    print("\nClass balance and length")
    for split in SPLITS:
        df = load_split(split)
        words = df.text.str.split().str.len()
        print(f"{split:<10} n={len(df):>6}  unsafe={df.label.mean():.1%}  "
              f"words: median {words.median():.0f}, 95th percentile {words.quantile(.95):.0f}")

    train = load_split("train")
    counts = (train[train.label == 1].categories.str.split(",").explode()
              .str.strip().replace("", pd.NA).dropna().value_counts())
    print("\nCategories among unsafe training prompts\n" + counts.to_string())

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(counts.index[::-1], counts.values[::-1], color=BLUE, height=0.65)
    style(ax, "Unsafe training prompts per category", "number of prompts")
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(out / "categories.png", dpi=150)
    print(f"\nChart saved to {out / 'categories.png'}")


if __name__ == "__main__":
    main()
