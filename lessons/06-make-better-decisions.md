# Module 6: Make better decisions

***Is the most accurate model necessarily the safest?***

Precision · recall · calibration · threshold optimization

> [!TIP]
> **Predict first.** To catch more unsafe prompts, should the threshold go up or down from 0.5?

## The idea

The model gives a score such as 0.63. *You* decide which score means "block".

| | Model flags it | Model allows it |
|---|---|---|
| **Really unsafe** | caught | **missed**: harm gets through |
| **Really safe** | **false alarm**: an innocent user is blocked | correct |

```math
\text{precision} = \frac{\text{caught}}{\text{caught} + \text{false alarms}} \qquad
\text{recall} = \frac{\text{caught}}{\text{caught} + \text{missed}}
```

Lower the threshold: fewer misses, more false alarms. Raise it: the reverse. For one model, no threshold escapes this. The right one depends on
what each mistake costs, which is a human judgement and not a maths result.

**Calibration** is a separate question: when the model says 80%, is it right 80% of the time? **Temperature scaling** divides the raw
score by one learned number $T$ to soften or sharpen its confidence.

## Run it

Repeat for `baseline`, `zero_shot`, `frozen` and `full`:

```bash
python 05_threshold.py --run lora
```
```bash
python calibration.py --run lora
```

## Read the code

- [`05_threshold.py`](../05_threshold.py): `choose()` tries every possible cut-off on **validation**; the table shows **test**.
- [`calibration.py`](../calibration.py): `ece()` measures the average gap between claimed and real.

| Strategy | Use it when |
|---|---|
| `default` (0.5) | never automatically; it is only a habit |
| `max_f1` | you have no strong view on costs |
| `fpr_budget` | "wrongly flag at most 10% of safe messages" |
| `min_cost` | "one miss is as bad as 5 false alarms" |

The brackets in the output are 95% ranges, from re-sampling the test set 1,000 times (the *bootstrap*).

## Experiment

Run `05_threshold.py` with `--miss-cost 1`, then `--miss-cost 20`. Which way does the cut-off move? Run it without the option afterwards,
since each run overwrites the saved result.

## Check yourself

Answer first, then open.

<details>
<summary>So, is the most accurate model the safest?</summary>

Not necessarily. Accuracy counts a miss and a false alarm as equal. A slightly less accurate model that misses far fewer dangerous prompts may be the safer one.

</details>

<details>
<summary>The test FPR came out above the 10% budget. Is that a bug?</summary>

No. The threshold met the budget on validation, and new data differs a little. Report the test number as it is. Adjusting the threshold until test looks good would be cheating.

</details>

<details>
<summary>Why does temperature scaling not change AUROC?</summary>

AUROC depends only on the order of scores, and dividing by a positive number keeps the order.

</details>

<details>
<summary>Can temperature scaling make calibration worse?</summary>

Yes. It can stretch or shrink confidence around 0.5, but cannot shift all scores up or down. If a model leans one way, look up <i>Platt scaling</i>, which adds that shift.

</details>

---

[← Module 5: Fine-tune efficiently](05-fine-tune-efficiently.md) · [All modules](../README.md#modules) · [Module 7: Discover where models fail →](07-where-models-fail.md)
