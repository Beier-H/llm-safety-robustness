# Module 2: Build your first classifier

***Can mathematics alone detect unsafe content?***

TF-IDF · logistic regression · sigmoid · optimization

> [!TIP]
> **Predict first.** Which five words will push a prompt most strongly towards "unsafe"?

## The idea

**1. Turn text into numbers.** TF-IDF gives each word a score: high if it is frequent in this prompt but rare in others.

**2. Add up evidence.** Each word $x_i$ gets a learned weight $w_i$. Positive means "looks unsafe".

```math
z = w_1 x_1 + w_2 x_2 + \dots + b
```

**3. Squeeze into a probability.** The **sigmoid** maps any number to between 0 and 1.

```math
p = \sigma(z) = \frac{1}{1 + e^{-z}}
```

**4. Learn the weights.** The **loss** says how wrong we are ($y$ is the true label):

```math
L = -\big[\, y \log p + (1-y) \log (1-p) \,\big]
```

Its slope for each weight turns out to be simply *(guess − truth) × input*. **Gradient descent** steps against that
slope, again and again. Every model in this course, however large, learns by this idea.

## Run it

Do it by hand on six sentences, with no ML library:

```bash
python demos/logistic.py
```

Then on the real data:

```bash
python 02_baseline.py
```

## Read the code

- [`demos/logistic.py`](../demos/logistic.py): `gradient()` is two lines. The script checks it against a direct measurement.
- [`02_baseline.py`](../02_baseline.py): the same maths with scikit-learn.

| Output | Plain meaning |
|---|---|
| recall | of the truly unsafe prompts, the share we caught |
| FPR | of the truly safe prompts, the share we wrongly flagged |
| F1 | one number balancing precision and recall |
| AUROC | chance that a random unsafe prompt scores above a random safe one (0.5 = coin flip) |
| AUPRC | precision averaged over recall levels; compare it with the unsafe share |

## Experiment

In the demo, set `lr` to `0.01`, then `0.1`. How far does the loss get in 200 steps?

## Check yourself

Answer first, then open.

<details>
<summary>Why does the loss start at 0.693?</summary>

All weights are 0, so every guess is 0.5, and −log(0.5) = 0.693. Remember this number: a neural network stuck near 0.69 on two classes is guessing.

</details>

<details>
<summary>The demo scores “steal time to help a person” as unsafe. Why?</summary>

It only adds up words. “steal” brings strong evidence and nothing can change its meaning. That is the problem Module 3 solves.

</details>

<details>
<summary>Why bother with a simple model at all?</summary>

It is the bar to clear. If a transformer with 82 million weights barely beats it, the extra cost needs a good reason.

</details>

---

[← Module 1: From text to data](01-from-text-to-data.md) · [All modules](../README.md#modules) · [Module 3: Inside the Transformer →](03-inside-the-transformer.md)
