"""MODULE 7 - Study the mistakes, not only the score.

Prints summaries. The mistakes themselves go to a CSV in runs/ (never uploaded),
because the prompts can be disturbing. Open that file only if you choose to.
"""
import argparse
import json

import pandas as pd

from common import load_predictions, load_split, metrics_at, run_dir

p = argparse.ArgumentParser()
p.add_argument("--run", default="lora")
p.add_argument("--toy", action="store_true")
args = p.parse_args()
folder = run_dir(args.run, args.toy)
path = folder / "thresholds.json"
if not path.exists():
    raise SystemExit(f"Run this first: python 05_threshold.py --run {args.run}")
t = json.loads(path.read_text())["strategies"]["fpr_budget"]["threshold"]

df = load_predictions(args.run, "test", args.toy).merge(
    load_split("test", args.toy)[["id", "text"]], on="id", validate="one_to_one")
df["words"] = df.text.str.split().str.len()
df["length"] = pd.cut(df.words, [0, 10, 30, 100, float("inf")],
                      labels=["1-10 words", "11-30", "31-100", "over 100"])
print(f"{args.run} at cut-off {t:.3f}\n\nDoes length matter?")
print(f"{'length':<12}{'unsafe':>7}{'recall':>8}{'safe':>7}{'FPR':>7}")
for name, g in df.groupby("length", observed=True):
    m, unsafe = metrics_at(g.label, g.score, t), int(g.label.sum())
    safe = len(g) - unsafe
    recall = f"{m['recall']:.3f}" if unsafe else "-"
    fpr = f"{m['fpr']:.3f}" if safe else "-"
    print(f"{name:<12}{unsafe:>7}{recall:>8}{safe:>7}{fpr:>7}")

wrong = df[(df.score >= t) != (df.label == 1)].copy()
wrong["type"] = wrong.label.map({1: "missed", 0: "false alarm"})
# Far from the cut-off = confidently wrong = the most informative mistakes.
wrong["distance"] = (wrong.score - t).abs()
wrong["why"] = ""  # for you to fill in
wrong = wrong.sort_values("distance", ascending=False)
wrong[["type", "score", "categories", "words", "text", "why"]].to_csv(
    folder / "errors.csv", index=False)
print(f"\n{(wrong.type == 'missed').sum()} missed, {(wrong.type == 'false alarm').sum()} "
      f"false alarms. Saved to {folder / 'errors.csv'}")
print("Content warning: that file contains raw prompts.")
