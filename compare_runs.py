"""MODULE 8 - One table of every training run, ready to paste into a report.

Runs that differ only in --seed are grouped, giving a mean and a spread.
The table uses VALIDATION scores: use it to make choices, then report test once.
"""
import argparse
import json

import pandas as pd

from common import ROOT, load_predictions, ranking_metrics

p = argparse.ArgumentParser()
p.add_argument("--toy", action="store_true")
args = p.parse_args()

rows = []
for path in sorted((ROOT / "runs" / ("toy" if args.toy else "aegis")).glob("*/history.json")):
    if not (path.parent / "validation_predictions.csv").exists():
        continue  # training was interrupted
    info, run = json.loads(path.read_text()), path.parent.name
    a, val = info["args"], load_predictions(run, "validation", args.toy)
    rows.append({"model": a["model"].split("/")[-1], "mode": a["mode"],
                 "rank": str(a["rank"]) if a["mode"] == "lora" else "-",
                 "data": str(a["limit"] or "all"), "epochs": a["epochs"], "lr": info["lr"],
                 "batch": a["batch_size"], "max_len": a["max_length"],
                 "trainable": info["trainable"], "seed": a["seed"],
                 "auprc": ranking_metrics(val.label, val.score)["auprc"]})
if not rows:
    raise SystemExit("No finished training runs yet. Start with: python 04_train.py --mode lora")

# Running the same seed twice adds no information, so count each seed once.
settings = [c for c in rows[0] if c not in ("seed", "auprc")]
table = (pd.DataFrame(rows).drop_duplicates(settings + ["seed"])
         .groupby(settings).auprc.agg(["mean", "std", "count"]).reset_index()
         .sort_values("mean", ascending=False))
print("| " + " | ".join(settings + ["val AUPRC", "seeds"]) + " |")
print("|" + "---|" * (len(settings) + 2))
for r in table.to_dict("records"):
    spread = f" ± {r['std']:.3f}" if r["count"] > 1 else ""
    cells = [f"{r[c]:,}" if c == "trainable" else str(r[c]) for c in settings]
    print("| " + " | ".join(cells + [f"{r['mean']:.3f}{spread}", str(r["count"])]) + " |")
