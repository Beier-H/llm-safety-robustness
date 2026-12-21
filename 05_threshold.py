"""MODULE 6 - Choose where to draw the line between "allow" and "flag".

Rule that matters most: choose on VALIDATION, report on TEST.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import (BLUE, INK, MUTED, ORANGE, load_predictions, metrics_at,
                    ranking_metrics, run_dir, save_json, style)


def choose(y, score, max_fpr, miss_cost):
    """Try every possible cut-off and return the best one for three goals."""
    # +inf means "flag nothing": always a legal option, with FPR 0.
    cuts = np.append(np.unique(score), np.inf)
    results = [(t, metrics_at(y, score, t)) for t in cuts]
    allowed = [(t, m) for t, m in results if m["fpr"] <= max_fpr]
    return {
        "default": 0.5,
        "max_f1": max(results, key=lambda r: r[1]["f1"])[0],
        # Among cut-offs within the false-alarm budget, catch the most.
        "fpr_budget": max(allowed, key=lambda r: (r[1]["recall"], -r[1]["fpr"]))[0],
        # Total cost if one missed unsafe prompt hurts as much as N false alarms.
        "min_cost": min(results, key=lambda r: miss_cost * r[1]["fn"] + r[1]["fp"])[0],
    }


def bootstrap(y, score, t, n=1000):
    """95% ranges: how much could the result move with a different test sample?"""
    rng, y, score = np.random.default_rng(0), np.asarray(y), np.asarray(score)
    draws = [metrics_at(y[i], score[i], t)
             for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return {k: np.percentile([d[k] for d in draws], [2.5, 97.5]).tolist()
            for k in ("recall", "fpr", "f1")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="lora")
    p.add_argument("--max-fpr", type=float, default=0.10, help="false-alarm budget")
    p.add_argument("--miss-cost", type=float, default=5, help="cost of a miss vs a false alarm")
    p.add_argument("--toy", action="store_true")
    args = p.parse_args()

    val = load_predictions(args.run, "validation", args.toy)
    test = load_predictions(args.run, "test", args.toy)
    thresholds = choose(val.label, val.score, args.max_fpr, args.miss_cost)

    r = ranking_metrics(test.label, test.score)
    print(f"{args.run}: test AUROC {r['auroc']:.3f}, AUPRC {r['auprc']:.3f}\n")
    print(f"{'strategy':<11} {'cut-off':>8} | {'val FPR':>7} | "
          f"{'recall [95% range]':^22} | {'FPR [95% range]':^22} | {'prec.':>5} | {'F1':>5}")
    results = {}
    for name, t in thresholds.items():
        v, m = (metrics_at(d.label, d.score, t) for d in (val, test))
        ci = bootstrap(test.label, test.score, t)
        cell = lambda k: f"{m[k]:.3f} [{ci[k][0]:.3f}-{ci[k][1]:.3f}]"
        print(f"{name:<11} {t:>8.3f} | {v['fpr']:>7.3f} | {cell('recall'):^22} | "
              f"{cell('fpr'):^22} | {m['precision']:>5.3f} | {m['f1']:>5.3f}")
        results[name] = {"threshold": float(t), "test": m, "test_95": ci}
    folder = run_dir(args.run, args.toy)
    save_json(folder / "thresholds.json", {"max_fpr": args.max_fpr, "miss_cost": args.miss_cost,
                                           "test_ranking": r, "strategies": results})

    grid = np.linspace(0, 1, 201)
    curve = [metrics_at(val.label, val.score, t) for t in grid]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(grid, [m["fnr"] for m in curve], color=BLUE, lw=2, label="missed unsafe (FNR)")
    ax.plot(grid, [m["fpr"] for m in curve], color=ORANGE, lw=2, label="false alarms (FPR)")
    if thresholds["fpr_budget"] <= 1:
        ax.axvline(thresholds["fpr_budget"], color=INK, lw=1, ls="--",
                   label=f"cut-off for FPR ≤ {args.max_fpr:.0%}")
    style(ax, f"The trade-off on validation data, {args.run}", "threshold", "error rate")
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper center",
              bbox_to_anchor=(0.5, -0.15), ncol=3)
    fig.tight_layout()
    fig.savefig(folder / "threshold.png", dpi=150)
    print(f"\nSaved thresholds.json and threshold.png in {folder}")


if __name__ == "__main__":
    main()
