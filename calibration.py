"""MODULE 6 - When the model says 80%, is it right 80% of the time?

Reads prediction files, so it works for any run. The temperature is fitted on
validation and judged on test.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import (BLUE, MUTED, ORANGE, load_predictions, ranking_metrics, run_dir,
                    save_json, style)


def bins(y, p, n_bins=10):
    """Group predictions by confidence: (mean predicted, share really unsafe, count)."""
    which = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return [(p[which == b].mean(), y[which == b].mean(), int((which == b).sum()))
            for b in range(n_bins) if (which == b).any()]


def ece(y, p):
    """Expected calibration error: the average gap between claimed and real."""
    return sum(n * abs(claimed - real) for claimed, real, n in bins(y, p)) / len(y)


def rescale(p, temperature):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) / temperature))


def nll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="lora")
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()
    val, test = (load_predictions(args.run, s, args.toy) for s in ("validation", "test"))
    yv, pv, yt, pt = (np.asarray(a) for a in (val.label, val.score, test.label, test.score))

    # T > 1 softens overconfident scores; T < 1 sharpens timid ones.
    candidates = np.geomspace(0.02, 20, 400)
    best = min(candidates, key=lambda t: nll(yv, rescale(pv, t)))
    after = rescale(pt, best)
    print(f"{args.run}: temperature {best:.2f} "
          f"({'was overconfident' if best > 1 else 'was underconfident'})")
    print(f"test ECE    before {ece(yt, pt):.3f}   after {ece(yt, after):.3f}")
    print(f"test AUROC  before {ranking_metrics(yt, pt)['auroc']:.3f}   "
          f"after {ranking_metrics(yt, after)['auroc']:.3f}   (the ranking does not change)")
    folder = run_dir(args.run, args.toy)
    save_json(folder / "calibration.json", {"temperature": float(best),
              "ece_before": float(ece(yt, pt)), "ece_after": float(ece(yt, after))})

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfect")
    for p, colour, name in ((pt, BLUE, "before"), (after, ORANGE, "after scaling")):
        claimed, real, _ = zip(*bins(yt, p))
        ax.plot(claimed, real, color=colour, lw=2, marker="o", ms=7, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    style(ax, f"Claimed vs real, {args.run} (test)", "predicted P(unsafe)", "share really unsafe")
    ax.legend(frameon=False, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(folder / "calibration.png", dpi=150)
    print(f"Saved calibration.png in {folder}")


if __name__ == "__main__":
    main()
