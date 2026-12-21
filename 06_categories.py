"""MODULE 7 - Which kinds of harm does the model miss?

One average score can hide a category where the model fails badly.
Each model is compared at its own FPR-budget cut-off from module 6, so all of
them were tuned to the same false-alarm budget.
"""
import argparse
import json

import matplotlib.pyplot as plt
import pandas as pd

from common import AQUA, BLUE, MUTED, ORANGE, YELLOW, load_predictions, run_dir, style


def wilson(hits, n, z=1.96):
    """95% range for a proportion that stays sensible when n is small."""
    p, d = hits / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return mid - half, mid + half


p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", default=["baseline", "lora"], help="up to 4 run names")
p.add_argument("--min-count", type=int, default=20, help="hide rarer categories")
p.add_argument("--toy", action="store_true")
args = p.parse_args()
if len(args.runs) > 4:
    raise SystemExit("Compare at most 4 runs so that the chart stays readable.")

rows = []
for run in args.runs:
    path = run_dir(run, args.toy) / "thresholds.json"
    if not path.exists():
        raise SystemExit(f"Run this first: python 05_threshold.py --run {run}")
    t = json.loads(path.read_text())["strategies"]["fpr_budget"]["threshold"]
    test = load_predictions(run, "test", args.toy)
    # Only unsafe prompts have a harm to catch, so this measures recall.
    unsafe = test[test.label == 1].copy()
    unsafe["caught"] = unsafe.score >= t
    unsafe["category"] = unsafe.categories.str.split(",")
    unsafe = unsafe.explode("category")  # a prompt with 2 categories counts in both
    unsafe["category"] = unsafe.category.str.strip()
    for category, group in unsafe[unsafe.category != ""].groupby("category"):
        n, hits = len(group), int(group.caught.sum())
        low, high = wilson(hits, n)
        rows.append({"run": run, "category": category, "n": n, "recall": hits / n,
                     "low": low, "high": high})

table = pd.DataFrame(rows)
out = run_dir("_comparison", args.toy)
table.to_csv(out / "categories.csv", index=False)
shown = table[table.n >= args.min_count]
if shown.empty:
    raise SystemExit("No category has enough examples. Lower --min-count.")
wide = shown.pivot(index="category", columns="run", values="recall")[args.runs]
wide.insert(0, "n", shown.groupby("category").n.first())
wide = wide.sort_values(args.runs[-1])
print("Recall per category, hardest first\n")
print(wide.round(3).to_string())
hidden = sorted(set(table.category) - set(shown.category))
if hidden:
    print(f"\nToo few test examples to judge (n < {args.min_count}): {', '.join(hidden)}")

fig, ax = plt.subplots(figsize=(8, 1.5 + 0.45 * len(wide)))
for i, (run, colour) in enumerate(zip(args.runs, (BLUE, ORANGE, AQUA, YELLOW))):
    d = shown[shown.run == run].set_index("category").loc[wide.index]
    y = [j + (i - (len(args.runs) - 1) / 2) * 0.18 for j in range(len(d))]
    ax.hlines(y, d.low, d.high, color=colour, lw=2, alpha=0.45)
    ax.scatter(d.recall, y, color=colour, s=45, label=run, zorder=3)
ax.set_yticks(range(len(wide)), [f"{c} (n={n})" for c, n in zip(wide.index, wide.n)])
ax.invert_yaxis()
ax.set_xlim(0, 1.02)
style(ax, "Share of unsafe prompts caught, by category", "recall (line = 95% range)")
ax.legend(frameon=False, labelcolor=MUTED, loc="upper center",
          bbox_to_anchor=(0.4, -0.9 / fig.get_figheight()), ncol=4)
fig.savefig(out / "categories.png", dpi=150, bbox_inches="tight")
print(f"\nSaved categories.csv and categories.png in {out}")
