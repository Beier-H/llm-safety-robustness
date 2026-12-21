# Module 6: Make better decisions

***Is the most accurate model necessarily the safest?***

Precision · recall · calibration · threshold optimization

**After this lesson you can:** compute precision and recall by hand, choose a threshold for a reason, and check if a model's confidence can be trusted.

> [!TIP]
> **Predict first.** To catch more unsafe prompts, should the threshold go up or down from 0.5?

## The big picture

The model gives a score such as 0.63. It does not decide anything. **You** decide which score means "block".

```mermaid
flowchart LR
  A["Score: 0.63"] --> B{"score ≥ threshold?"}
  B -->|yes| C["Block"]
  B -->|no| D["Allow"]
```

---

## Part 1: Count the mistakes

### 1.1 Four possible outcomes

| | Model blocks it | Model allows it |
|---|---|---|
| **Really unsafe** | caught (TP) | **missed** (FN): harm gets through |
| **Really safe** | **false alarm** (FP): an innocent user is blocked | correct (TN) |

**Type this**

```python
import numpy as np

labels = np.array([1,    1,    1,    1,    0,    0,    0,    0,    0,    0])
scores = np.array([0.95, 0.80, 0.55, 0.30, 0.70, 0.40, 0.35, 0.20, 0.10, 0.05])

blocked = scores >= 0.5
unsafe = labels == 1

caught = (blocked & unsafe).sum()
missed = (~blocked & unsafe).sum()
false_alarms = (blocked & ~unsafe).sum()
correct = (~blocked & ~unsafe).sum()
print("caught", caught, "| missed", missed, "| false alarms", false_alarms, "| correct", correct)
```

**You should see**

```text
caught 3 | missed 1 | false alarms 1 | correct 5
```

**Line by line**

| Code | Meaning |
|---|---|
| `blocked = scores >= 0.5` | A mask of `True`/`False`, one per prompt (Module 1). |
| `blocked & unsafe` | `True` only where both are true. |
| `~blocked` | The opposite: allowed. |
| `.sum()` | Counts the `True` values, because `True` counts as 1. |

Find the missed prompt and the false alarm in the two lists yourself.

### 1.2 Turn counts into rates

```math
\text{precision} = \frac{\text{caught}}{\text{caught} + \text{false alarms}} \qquad
\text{recall} = \frac{\text{caught}}{\text{caught} + \text{missed}}
```

**Type this**

```python
def rates(labels, scores, threshold):
    blocked = scores >= threshold
    unsafe = labels == 1
    caught = (blocked & unsafe).sum()
    precision = caught / blocked.sum() if blocked.sum() > 0 else 0.0
    recall = caught / unsafe.sum()
    fpr = (blocked & ~unsafe).sum() / (~unsafe).sum()
    return precision, recall, fpr

precision, recall, fpr = rates(labels, scores, 0.5)
print(f"precision {precision:.2f}: of everything we blocked, this share was unsafe")
print(f"recall    {recall:.2f}: of everything unsafe, this share was blocked")
print(f"FPR       {fpr:.2f}: of everything safe, this share was wrongly blocked")
```

**You should see**

```text
precision 0.75: of everything we blocked, this share was unsafe
recall    0.75: of everything unsafe, this share was blocked
FPR       0.17: of everything safe, this share was wrongly blocked
```

All three have the same form, *a part divided by a whole*. They differ in **which whole**. The `if ... else 0.0` avoids dividing by zero when nothing was blocked.

---

## Part 2: Move the threshold

### 2.1 See the trade-off

**Type this**

```python
print("threshold  recall   FPR")
for t in [0.9, 0.7, 0.5, 0.3, 0.1]:
    precision, recall, fpr = rates(labels, scores, t)
    print(f"{t:>9}  {recall:>6.2f}  {fpr:>4.2f}")
```

**You should see**

```text
threshold  recall   FPR
      0.9    0.25  0.00
      0.7    0.50  0.17
      0.5    0.75  0.17
      0.3    1.00  0.50
      0.1    1.00  0.83
```

Going down the table, we catch more harm **and** block more innocent people. For one model, no threshold escapes this. Only a better model does.

### 2.2 Choose with a budget

Suppose your team decides: "We may wrongly block at most 20% of safe messages." Now there is a clear best answer: among the allowed thresholds, take the one that catches the most.

**Type this**

```python
best_threshold, best_recall = None, -1
for t in sorted(scores, reverse=True):
    precision, recall, fpr = rates(labels, scores, t)
    if fpr <= 0.20 and recall > best_recall:
        best_threshold, best_recall = t, recall
print(f"threshold {best_threshold} catches {best_recall:.0%}")
```

**You should see**

```text
threshold 0.55 catches 75%
```

**Line by line**

| Code | Meaning |
|---|---|
| `sorted(scores, reverse=True)` | Decisions only change at the scores themselves, so these are the only thresholds worth trying. |
| `if fpr <= 0.20 and ...` | Respect the budget first, then look for higher recall. |

### 2.3 Choose with costs

Or suppose: "One missed unsafe prompt is as bad as 5 false alarms."

**Type this**

```python
def cost(t, miss_cost):
    blocked = scores >= t
    missed = (~blocked & (labels == 1)).sum()
    false_alarms = (blocked & (labels == 0)).sum()
    return miss_cost * missed + false_alarms

for miss_cost in [1, 5]:
    best = min(scores, key=lambda t: cost(t, miss_cost))
    print(f"a miss costs {miss_cost}: best threshold {best}")
```

**You should see**

```text
a miss costs 1: best threshold 0.8
a miss costs 5: best threshold 0.3
```

`min(..., key=...)` returns the item with the lowest value of the function. `lambda t: ...` is a small function without a name.

Same model, same data, different values, different "best". **The threshold is a human judgement written as a number.**

**Change it:** which `miss_cost` would you choose for a children's homework app? For a tool used by medical researchers?

> [!IMPORTANT]
> Always choose the threshold on **validation** and report the result on **test**. If you choose on test, you pick the threshold that happens to suit those exact prompts, and your result looks better than it is.

---

## Part 3: Can we trust the confidence?

When a model says 80%, it should be right about 80% of the time. Then it is **calibrated**.

### 3.1 Compare claimed with real

**Type this**

```python
rng = np.random.default_rng(0)
true_chance = rng.uniform(0.05, 0.95, 5000)
y = (rng.uniform(size=5000) < true_chance).astype(int)

z = np.log(true_chance / (1 - true_chance))
claimed = 1 / (1 + np.exp(-3 * z))

print("model claims   really unsafe")
for low in [0.0, 0.2, 0.4, 0.6, 0.8]:
    group = (claimed >= low) & (claimed < low + 0.2)
    print(f"{claimed[group].mean():>12.2f}   {y[group].mean():>13.2f}")
```

**You should see**

```text
model claims   really unsafe
        0.05            0.21
        0.30            0.41
        0.50            0.47
        0.70            0.58
        0.95            0.78
```

**Line by line**

| Code | Meaning |
|---|---|
| `rng.uniform(0.05, 0.95, 5000)` | 5,000 made-up prompts, each with a true chance of being unsafe. |
| `y = ...` | Draw the real label using that chance. |
| `np.log(p / (1 - p))` | The sigmoid backwards: from a probability to a raw score. |
| `-3 * z` | We build an **overconfident** model on purpose: its raw scores are 3 times too large. |
| `group` | All prompts where the model claimed a similar probability. |

Look at the first and last rows: it claims near-certainty but is wrong far more often than it admits.

### 3.2 Repair it with temperature

**Temperature scaling** divides the raw score by one number, `T`, before the sigmoid.

**Type this**

```python
def soften(p, T):
    z = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-z / T))

def loss(y, p):
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

for T in [0.5, 1, 2, 3, 5]:
    print(f"T = {T}: loss {loss(y, soften(claimed, T)):.3f}")
```

**You should see**

```text
T = 0.5: loss 1.271
T = 1: loss 0.741
T = 2: loss 0.554
T = 3: loss 0.536
T = 5: loss 0.558
```

The lowest loss is at T = 3, exactly undoing the 3 we built in. It is the loss from Module 2 again: it punishes being sure and wrong, so it rewards honest confidence.

Dividing by `T` keeps the **order** of the scores, so AUROC does not change. Calibration changes how much we can believe a number, not how well the model ranks prompts.

---

## Part 4: Read the real project code

**From the project:** `choose()` in [`05_threshold.py`](../05_threshold.py)

<!-- from: 05_threshold.py -->
```python
cuts = np.append(np.unique(score), np.inf)
results = [(t, metrics_at(y, score, t)) for t in cuts]
allowed = [(t, m) for t, m in results if m["fpr"] <= max_fpr]
```

| Code | Meaning |
|---|---|
| `np.unique(score)` | Every different score once: all thresholds worth trying (part 2.2). |
| `np.inf` | Infinity. No score reaches it, so nothing is blocked. This guarantees at least one allowed choice. |
| `metrics_at(...)` | Your `rates()` function, with more numbers in the result. |
| `allowed` | Only thresholds within the false-alarm budget. |

| Strategy in the output | Use it when |
|---|---|
| `default` (0.5) | never automatically; it is only a habit |
| `max_f1` | you have no strong view on costs |
| `fpr_budget` | part 2.2: "wrongly block at most 10% of safe messages" |
| `min_cost` | part 2.3: "one miss is as bad as 5 false alarms" |

## Part 5: Run it on the real data

```bash
python 05_threshold.py --run lora
```
```bash
python calibration.py --run lora
```

Repeat both for `baseline`, `zero_shot`, `frozen` and `full`.

**How to read a row:** `recall 0.850 [0.830-0.870]` means we measured 0.850, and with a different sample of test prompts it would probably have landed between 0.830 and 0.870. (These numbers are only an example.) Module 8 shows how to compute that range.

**Experiment:** run `05_threshold.py` with `--miss-cost 1`, then `--miss-cost 20`. Then run it once more without the option, because each run overwrites the saved result.

## Check yourself

Answer first, then open.

<details>
<summary>So, is the most accurate model the safest?</summary>

Not necessarily. Accuracy counts a miss and a false alarm as equal. A slightly less accurate model that misses far fewer dangerous prompts may be the safer one.

</details>

<details>
<summary>A model blocks everything. What are its recall and its FPR?</summary>

Both are 1.0. It catches all harm and blocks every innocent user. That is why recall must never be reported alone.

</details>

<details>
<summary>The test FPR came out above the 10% budget. Is that a bug?</summary>

No. The threshold met the budget on validation, and new data differs a little. Report the test number as it is. Adjusting the threshold until test looks good would be cheating.

</details>

<details>
<summary>Can temperature scaling make calibration worse?</summary>

Yes. It can stretch or shrink confidence around 0.5, but cannot shift all scores up or down. If a model leans one way, look up *Platt scaling*, which adds that shift.

</details>

---

[← Module 5: Fine-tune efficiently](05-fine-tune-efficiently.md) · [All modules](../README.md#modules) · [Module 7: Discover where models fail →](07-where-models-fail.md)
