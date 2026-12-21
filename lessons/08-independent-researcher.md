# Module 8: Become an independent researcher

***How do we turn experiments into defensible conclusions?***

Ablation studies · reproducibility · research reports

**After this lesson you can:** tell a real improvement from luck, design a fair experiment, and write a report others can check.

> [!TIP]
> **Predict first.** Train the same model twice with different seeds. How far apart will the scores be?

## The big picture

"My model scored 0.91" is an observation. "Method A is better than method B" is a **claim**, and claims need evidence.

```mermaid
flowchart LR
  A["Question"] --> B["Prediction"]
  B --> C["Change<br/>one thing"]
  C --> D["Several<br/>seeds"]
  D --> E["Compare on<br/>validation"]
  E --> F["Report<br/>test once"]
```

---

## Part 1: How much is luck?

### 1.1 An experiment as a function

We make artificial data and train a small model. Wrapping it in a function lets us repeat it with one setting changed.

**Type this**

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

X, y = make_classification(n_samples=1400, n_features=20, n_informative=6, flip_y=0.1, random_state=0)
X_train, y_train = X[:400], y[:400]
X_val, y_val = X[400:], y[400:]

def experiment(seed=0, hidden=16, n_train=400):
    model = MLPClassifier(hidden_layer_sizes=(hidden,), max_iter=60, random_state=seed)
    model.fit(X_train[:n_train], y_train[:n_train])
    return roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

import warnings
warnings.filterwarnings("ignore")

for seed in range(5):
    print(f"seed {seed}: {experiment(seed=seed):.3f}")
```

**You should see**

```text
seed 0: 0.855
seed 1: 0.823
seed 2: 0.871
seed 3: 0.835
seed 4: 0.855
```

**Line by line**

| Code | Meaning |
|---|---|
| `make_classification(...)` | Invents a two-class dataset. `flip_y=0.1` makes some labels random, like real annotation mistakes. |
| `MLPClassifier` | A small neural network from scikit-learn. |
| `random_state=seed` | The **seed** decides the random starting weights and the order of the data. |
| `seed=0, hidden=16, n_train=400` | Defaults. We can change one and leave the rest alone. |
| `warnings.filterwarnings("ignore")` | Hides a message that training stopped early. We chose that on purpose. |

Nothing changed except the seed, yet the scores differ. **That spread is your noise.**

### 1.2 Mean and spread

**Type this**

```python
def repeat(**settings):
    scores = [experiment(seed=s, **settings) for s in range(5)]
    return np.mean(scores), np.std(scores, ddof=1)

mean, spread = repeat()
print(f"{mean:.3f} ± {spread:.3f}")
```

**You should see**

```text
0.848 ± 0.019
```

**Line by line**

| Code | Meaning |
|---|---|
| `**settings` | Collects any named options and passes them on, so `repeat(hidden=4)` calls `experiment(seed=s, hidden=4)`. |
| `np.std(..., ddof=1)` | The **standard deviation**: a typical distance from the mean. `ddof=1` is the version for a small sample. |

Now you can judge improvements: a gain much smaller than the spread is not evidence.

---

## Part 2: Ablation, change one thing

An **ablation study** starts from one setup and changes a single part at a time.

**Type this**

```python
runs = {
    "standard":           {},
    "smaller network":    {"hidden": 4},
    "a quarter of data":  {"n_train": 100},
}
for name, settings in runs.items():
    mean, spread = repeat(**settings)
    print(f"{name:<19}{mean:.3f} ± {spread:.3f}")
```

**You should see**

```text
standard           0.848 ± 0.019
smaller network    0.781 ± 0.046
a quarter of data  0.788 ± 0.026
```

Compare each row with "standard", and compare the difference with the spreads. Each row answers one question, because each changes one thing.

**Change it:** add a row that changes both, `{"hidden": 4, "n_train": 100}`. If only that row existed, could you say which change did the damage?

---

## Part 3: How sure is a test result?

You have one test set. Would another have given the same score? The **bootstrap** imitates new test sets by drawing from your own, with repeats.

**Type this**

```python
rng = np.random.default_rng(0)
caught = np.array([1] * 85 + [0] * 15)
print(f"measured recall: {caught.mean():.2f}")

imagined = []
for _ in range(1000):
    sample = rng.choice(caught, size=len(caught), replace=True)
    imagined.append(sample.mean())

low, high = np.percentile(imagined, [2.5, 97.5])
print(f"95% range: {low:.2f} to {high:.2f}")
```

**You should see**

```text
measured recall: 0.85
95% range: 0.78 to 0.92
```

**Line by line**

| Code | Meaning |
|---|---|
| `[1] * 85 + [0] * 15` | 100 unsafe prompts, 85 of them caught. |
| `replace=True` | A prompt may be drawn twice or not at all. That makes each sample different. |
| `np.percentile(..., [2.5, 97.5])` | Cut off the lowest and highest 2.5%. The middle 95% remains. |

With 100 examples the range is wide. **Change it:** try 850 and 150. The recall is the same. What happens to the range?

This is where the brackets in Module 6 come from. In [`05_threshold.py`](../05_threshold.py):

<!-- from: 05_threshold.py -->
```python
draws = [metrics_at(y[i], score[i], t)
         for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
```

`rng.integers(0, len(y), len(y))` draws random row numbers. Using the same rows for labels and scores keeps each pair together.

---

## Part 4: Run your own experiments

First, your noise:

```bash
python 04_train.py --mode lora --seed 1 --name lora_s1
```
```bash
python 04_train.py --mode lora --seed 2 --name lora_s2
```

Then change one thing, for example the amount of data:

```bash
python 04_train.py --mode lora --limit 2000 --name lora_2k
```
```bash
python 04_train.py --mode lora --limit 8000 --name lora_8k
```

Collect everything in one table, ready for your report:

```bash
python compare_runs.py
```

It does what you did in part 1.2. From [`compare_runs.py`](../compare_runs.py):

<!-- from: compare_runs.py -->
```python
table = (pd.DataFrame(rows).drop_duplicates(settings + ["seed"])
         .groupby(settings).auprc.agg(["mean", "std", "count"]).reset_index()
         .sort_values("mean", ascending=False))
```

Runs with equal settings form one group, and each group becomes one row with its mean, spread and number of seeds.

## Part 5: Write your report

Copy this into a new file called `REPORT.md`:

```markdown
# Title: the question, not the method
**Claim.** One sentence, with a number and its range.
**Setup.** Data version, cleaning, models, settings, seeds.
**Results.** One table and one chart. Test numbers appear once.
**Ablation.** What changed, what stayed fixed, what it showed.
**Where it fails.** Categories, robustness, fairness.
**Limits.** What this does NOT show.
**Reproduce.** The exact commands.
```

## Your own research

1. **Train for robustness.** Add typos to some training prompts, using your function from Module 7. What does it cost on clean text?
2. **Compare encoders.** Pass another model to `--model`. If LoRA finds no layers, print the model and add their names.
3. **Judge responses.** Aegis labels those too. Careful: some of those labels were made by other models, not people.
4. **Predict the category**, not only safe or unsafe.
5. **Use LoRA on the chat model** from Module 3.

## Check yourself

Answer first, then open.

<details>
<summary>You tried 30 settings and report the best validation score. What is wrong?</summary>

With 30 tries, one will look good by luck. Say how many you tried, and confirm the winner on test once.

</details>

<details>
<summary>LoRA scores 0.90 ± 0.01 and full 0.91 ± 0.01. Which is better?</summary>

You cannot tell. An honest conclusion: "we found no clear difference, and LoRA trained 0.9% of the weights." That is a useful result.

</details>

<details>
<summary>What is the difference between the spread over seeds and the bootstrap range?</summary>

Seeds ask: what if I **trained** again? The bootstrap asks: what if I **tested** on other prompts? They are two different kinds of luck.

</details>

<details>
<summary>Is a negative result worth publishing?</summary>

Yes, if the experiment was fair. It saves others the same work.

</details>

---

[← Module 7: Discover where models fail](07-where-models-fail.md) · [All modules](../README.md#modules)
