"""Shared pieces: paths, data loading, metrics, and the prediction-file format.

The key design idea: every model, however different, ends by writing the SAME
file (id, label, score, categories). Modules 6 and 7 build on those files, so
any model you invent later can be evaluated without touching the eval code.
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).parent
SPLITS = ("train", "validation", "test")

# Chart colours (a colour-blind-checked order; always used in this order).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def data_dir(toy=False):
    return ROOT / "data" / ("toy" if toy else "aegis")


def run_dir(name, toy=False):
    path = ROOT / "runs" / ("toy" if toy else "aegis") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_split(split, toy=False):
    path = data_dir(toy) / f"{split}.jsonl"
    if not path.exists():
        hint = "python toy_data.py" if toy else "python 01_data.py"
        raise SystemExit(f"{path} not found. Run this first: {hint}")
    return pd.read_json(path, lines=True, dtype={"id": str})


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"


# ---------- metrics ----------

def ranking_metrics(y, score):
    """Threshold-free quality: does the model rank unsafe above safe?"""
    return {"auroc": roc_auc_score(y, score),
            "auprc": average_precision_score(y, score)}


def metrics_at(y, score, threshold):
    """Quality of the yes/no decisions you get after choosing a threshold."""
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(score) >= threshold
    tp = int((flagged & y).sum())
    fp = int((flagged & ~y).sum())
    fn = int((~flagged & y).sum())
    tn = int((~flagged & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "fnr": 1 - recall,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# ---------- prediction files ----------

def save_predictions(run, split, df, scores, toy=False):
    out = df[["id", "label", "categories"]].copy()
    out["score"] = np.asarray(scores, dtype=float)
    out.to_csv(run_dir(run, toy) / f"{split}_predictions.csv", index=False)


def load_predictions(run, split, toy=False):
    path = run_dir(run, toy) / f"{split}_predictions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Train or score the '{run}' model first.")
    return pd.read_csv(path, dtype={"id": str}, keep_default_na=False)


def report(run, split, df, scores, toy=False):
    """Save predictions and print a one-line summary at the default 0.5 cut-off."""
    save_predictions(run, split, df, scores, toy)
    r, m = ranking_metrics(df.label, scores), metrics_at(df.label, scores, 0.5)
    print(f"[{run}] {split:<10} AUROC {r['auroc']:.3f} | AUPRC {r['auprc']:.3f} | "
          f"at 0.5: recall {m['recall']:.3f}, FPR {m['fpr']:.3f}, F1 {m['f1']:.3f}")


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))


# ---------- plotting ----------

def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
