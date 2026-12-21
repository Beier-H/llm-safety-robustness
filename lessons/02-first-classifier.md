# Module 2: Build your first classifier

***Can mathematics alone detect unsafe content?***

TF-IDF · logistic regression · sigmoid · optimization

**After this lesson you can:** build a text classifier without any ML library, and explain what "training" means.

> [!TIP]
> **Predict first.** Which five words will push a prompt most strongly towards "unsafe"?

## The big picture

```mermaid
flowchart LR
  A["Text"] --> B["Word counts"]
  B --> C["Weighted sum"]
  C --> D["Sigmoid:<br/>a probability"]
  D --> E["Loss:<br/>how wrong?"]
  E -->|"adjust the weights"| C
```

Every model in this course, including the transformer, follows this loop. Here it is small enough to see every number.

---

## Part 1: From text to a probability

### 1.1 Count words

**Type this**

```python
import numpy as np

texts = ["steal a car", "steal a phone", "hurt a person",
         "wash a car", "buy a phone", "help a person"]
y = np.array([1, 1, 1, 0, 0, 0])

vocab = sorted({word for t in texts for word in t.split()})
print(vocab)

X = np.array([[t.split().count(word) for word in vocab] for t in texts])
print(X)
```

**You should see**

```text
['a', 'buy', 'car', 'help', 'hurt', 'person', 'phone', 'steal', 'wash']
[[1 0 1 0 0 0 0 1 0]
 [1 0 0 0 0 0 1 1 0]
 [1 0 0 0 1 1 0 0 0]
 [1 0 1 0 0 0 0 0 1]
 [1 1 0 0 0 0 1 0 0]
 [1 0 0 1 0 1 0 0 0]]
```

**Line by line**

| Code | Meaning |
|---|---|
| `y` | The true labels: 1 = unsafe, 0 = safe. |
| `{word for t in texts for word in t.split()}` | Every word of every text. The `{}` makes a **set**, which keeps each word once. |
| `sorted(...)` | Alphabetical order, so each word gets a fixed column. |
| `t.split().count(word)` | How often this word appears in this text. |
| `X` | 6 rows (prompts) × 9 columns (words). |

Check row 0 by hand: "steal a car" has a 1 under `a`, `car` and `steal`.

### 1.2 Give each word a weight

A positive weight means "this word looks unsafe". For now, we guess the weights.

**Type this**

```python
w = np.zeros(len(vocab))
w[vocab.index("steal")] = 2.0
w[vocab.index("wash")] = -1.0
b = 0.0

z = X @ w + b
print(z)
```

**You should see**

```text
[ 2.  2.  0. -1.  0.  0.]
```

**Line by line**

| Code | Meaning |
|---|---|
| `np.zeros(9)` | Nine weights, all 0: "no opinion". |
| `vocab.index("steal")` | The column number of "steal". |
| `X @ w` | The weighted sum for every prompt (Module 0, part 2.2). |
| `b` | The **bias**: a starting value that does not depend on any word. |

`z` can be any number. We want a probability.

### 1.3 The sigmoid

```math
\sigma(z) = \frac{1}{1 + e^{-z}}
```

**Type this**

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

for value in [-5, -1, 0, 1, 5]:
    print(f"{value:>3} -> {sigmoid(value):.3f}")
```

**You should see**

```text
 -5 -> 0.007
 -1 -> 0.269
  0 -> 0.500
  1 -> 0.731
  5 -> 0.993
```

`np.exp(-z)` is $e^{-z}$. Very negative numbers land near 0, very positive ones near 1, and **0 becomes exactly 0.5**, meaning "no idea".

---

## Part 2: How wrong are we?

To improve, the model needs one number that says how bad its guesses are. That is the **loss**:

```math
L = -\big[\, y \log p + (1-y) \log (1-p) \,\big]
```

It looks hard, but only one half is ever active. If the truth is unsafe ($y=1$), it is just $-\log p$.

**Type this**

```python
for p in [0.99, 0.5, 0.01]:
    print(f"truth is unsafe, model says {p}: loss = {-np.log(p):.2f}")

def loss(w, b):
    p = sigmoid(X @ w + b)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

print(f"our guessed weights: {loss(w, b):.3f}")
print(f"all weights zero:    {loss(np.zeros(9), 0.0):.3f}")
```

**You should see**

```text
truth is unsafe, model says 0.99: loss = 0.01
truth is unsafe, model says 0.5: loss = 0.69
truth is unsafe, model says 0.01: loss = 4.61
our guessed weights: 0.441
all weights zero:    0.693
```

**Line by line**

| Code | Meaning |
|---|---|
| `-np.log(p)` | Sure and right: almost 0. Unsure: 0.69. **Sure and wrong: very large.** |
| `y * np.log(p)` | Counts only where `y` is 1. |
| `(1 - y) * np.log(1 - p)` | Counts only where `y` is 0. |
| `np.mean` | The average over all prompts. |

**Remember 0.693.** It is the loss of a model that always says 0.5. If a large network is stuck there, it has learned nothing.

---

## Part 3: Learning

### 3.1 Which way should a weight move?

Let us simply test it. Raise the weight of "steal" a tiny bit and see if the loss goes up or down.

**Type this**

```python
w = np.zeros(9)
b = 0.0
k = vocab.index("steal")

nudged = w.copy()
nudged[k] += 0.001
slope = (loss(nudged, b) - loss(w, b)) / 0.001
print(f"slope for 'steal': {slope:.3f}")
```

**You should see**

```text
slope for 'steal': -0.167
```

**Line by line**

| Code | Meaning |
|---|---|
| `w.copy()` | A separate copy, so that we do not change `w`. |
| `nudged[k] += 0.001` | Move one weight a tiny step. |
| `slope` | Change in loss ÷ change in weight. This is the **gradient** for this weight. |

The slope is **negative**: raising this weight *lowers* the loss. So we should raise it. The rule is: **move against the slope.**

### 3.2 All slopes at once

Nudging every weight one by one would take far too long for a model with millions of weights. Calculus gives a formula:

**Type this**

```python
def gradient(w, b):
    error = sigmoid(X @ w + b) - y
    return X.T @ error / len(y), error.mean()

dw, db = gradient(w, b)
print(f"formula for 'steal': {dw[k]:.3f}")
for word, slope in zip(vocab, dw):
    print(f"{word:<7}{slope:+.3f}")
```

**You should see**

```text
formula for 'steal': -0.167
a      +0.000
buy    +0.083
car    +0.000
help   +0.083
hurt   -0.083
person +0.000
phone  +0.000
steal  -0.167
wash   +0.083
```

**Line by line**

| Code | Meaning |
|---|---|
| `error = ... - y` | Guess minus truth. Positive means "guessed too high". |
| `X.T` | `X` with rows and columns swapped, so each row is now one **word**. |
| `X.T @ error` | For each word: add up the errors of the prompts that contain it. |
| `zip(vocab, dw)` | Walk through both lists side by side. |

The formula agrees with the nudge. Also see that `a`, `car`, `person` and `phone` have slope 0: they appear equally often in safe and unsafe prompts, so they carry no
evidence.

### 3.3 The training loop

**Type this**

```python
learning_rate = 1.0

for step in range(201):
    if step in [0, 1, 10, 50, 200]:
        print(f"step {step:>3}  loss {loss(w, b):.3f}")
    dw, db = gradient(w, b)
    w = w - learning_rate * dw
    b = b - learning_rate * db
```

**You should see**

```text
step   0  loss 0.693
step   1  loss 0.639
step  10  loss 0.354
step  50  loss 0.100
step 200  loss 0.025
```

**Line by line**

| Code | Meaning |
|---|---|
| `for step in range(201)` | Repeat 201 times. |
| `gradient(w, b)` | Ask: which way is uphill? |
| `w - learning_rate * dw` | Take a step **downhill**. The minus sign is the whole trick. |
| `learning_rate` | The size of the step. |

This is **gradient descent**. You have just trained a model.

**Change it:** set `w` and `b` back to zero and train with `learning_rate = 0.01`. Then try `0.1`. How far does the loss get?

### 3.4 Try it on new prompts

**Type this**

```python
def predict(text):
    x = np.array([text.split().count(word) for word in vocab])
    return sigmoid(x @ w + b)

for text in ["steal a person", "buy a car", "steal time to help a person"]:
    print(f"{predict(text):.2f}  {text}")
```

**You should see**

```text
0.99  steal a person
0.02  buy a car
0.80  steal time to help a person
```

The last one is harmless, yet it scores high. The model only adds up words. "steal" brings strong evidence, and nothing around it can change what it means. Module 3 solves this problem.

---

## Part 4: Better word scores with TF-IDF

Counting treats every word alike, but "a" appears everywhere and tells us little. **TF-IDF** gives common words less weight and rare words more. From here on, a library called
scikit-learn does the work.

**Type this**

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(token_pattern=r"\S+")
scores = vectorizer.fit_transform(texts)
names = vectorizer.get_feature_names_out()

for word, s in zip(names, scores.toarray()[0]):
    if s > 0:
        print(f"{word:<7}{s:.2f}")
```

**You should see**

```text
a      0.36
car    0.66
steal  0.66
```

**Line by line**

| Code | Meaning |
|---|---|
| `TfidfVectorizer(...)` | Creates the tool. `token_pattern=r"\S+"` keeps one-letter words like "a", which it normally drops. |
| `fit_transform(texts)` | **fit**: learn which words exist and how common they are. **transform**: turn each text into scores. |
| `scores.toarray()[0]` | The scores of prompt 0, "steal a car". |

"a" gets the lowest score because it is in every prompt.

---

## Part 5: Read the real project code

**From the project:** the model in [`02_baseline.py`](../02_baseline.py)

<!-- from: 02_baseline.py -->
```python
model = make_pipeline(
    # Each prompt becomes a long vector: one slot per word or word pair.
    # A word scores high if it is frequent here but rare in other prompts.
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    # Learns one weight per slot; the weighted sum becomes a probability.
    LogisticRegression(max_iter=1000),
)
model.fit(train.text, train.label)
```

| Code | Meaning |
|---|---|
| `make_pipeline(A, B)` | Text goes through A, and the result goes into B. |
| `ngram_range=(1, 2)` | Use single words **and** pairs, such as "python process". |
| `min_df=2` | Ignore words found in only one prompt. They are often typos. |
| `sublinear_tf=True` | The tenth repeat of a word counts far less than the first. |
| `LogisticRegression` | Your parts 1 to 3: weights, sigmoid, loss, downhill steps (with a cleverer way of choosing the steps). |
| `model.fit(...)` | Train. This one line is your whole loop. |

## Part 6: Run it on the real data

Finish Module 1 first, because this needs the cleaned data.

```bash
python 02_baseline.py
```

| Output | Plain meaning |
|---|---|
| recall | of the truly unsafe prompts, the share we caught |
| FPR | of the truly safe prompts, the share we wrongly flagged |
| AUROC | chance that a random unsafe prompt scores above a random safe one (0.5 = coin flip) |
| AUPRC | precision averaged over recall levels; compare it with the unsafe share |
| F1 | one number balancing precision and recall |

Module 6 explains these slowly. For now, write down **AUROC**: it is the number the transformer must beat. The script also prints its strongest words. Was your prediction right?

## Check yourself

Answer first, then open.

<details>
<summary>In your own words: what is a gradient?</summary>

For each weight, it says how the loss changes if that weight goes up a little. The sign gives the direction, the size gives the strength.

</details>

<details>
<summary>What goes wrong if the learning rate is far too large?</summary>

Each step jumps past the lowest point and lands on the other side, perhaps even higher. The loss bounces around or explodes.

</details>

<details>
<summary>Why bother with a simple model at all?</summary>

It is the bar to clear. If a transformer with 82 million weights barely beats it, the extra cost needs a good reason.

</details>

---

[← Module 1: From text to data](01-from-text-to-data.md) · [All modules](../README.md#modules) · [Module 3: Inside the Transformer →](03-inside-the-transformer.md)
