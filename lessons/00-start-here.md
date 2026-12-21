# Module 0: Start here

***What do I need to know before Module 1?***

How the lessons work · just enough Python · arrays and shapes · reading errors

You need no transformer knowledge and only a little Python. If you can read a `for` loop, you are ready.

## How every lesson works

Each lesson builds one idea from tiny pieces of code. Every piece has the same four parts:

| Part | What you do |
|---|---|
| **Type this** | Type the block yourself. Do not paste: typing makes you notice each symbol. |
| **You should see** | Compare with your output. |
| **Line by line** | Read what each line does and why it is there. |
| **Change it** | Change one thing, predict the result, run again. |

Only at the end of a lesson do you open the real project file. By then you will have built a small version of it yourself.

You will meet two kinds of code box:

- **Type this**: tiny code that runs in a second and needs no downloads.
- **From the project**: a piece of a real file in this repo. Just read it. Do not type it.

## Where to type

**Option A, easiest: Google Colab.** Go to [colab.research.google.com](https://colab.research.google.com), create a notebook, and type each block into
its own cell. Press Shift + Enter to run a cell. Nothing to install.

**Option B: your computer.** Follow [Set up](../README.md#set-up) first. In the project folder, create a file called `practice.py`. Add each block **below** the
previous ones, save, and run the file in the terminal:

```bash
python practice.py
```

The whole file runs from the top each time, so earlier output appears again. Start a new practice file for each lesson.

> [!IMPORTANT]
> Blocks in one lesson build on each other. If you see `NameError`, you probably skipped an earlier block.

---

## Part 1: Python you will use all the time

### 1.1 Lists, and doing something to every item

**Type this**

```python
scores = [0.9, 0.2, 0.7]

doubled = []
for s in scores:
    doubled.append(s * 2)
print(doubled)

doubled = [s * 2 for s in scores]
print(doubled)
```

**You should see**

```text
[1.8, 0.4, 1.4]
[1.8, 0.4, 1.4]
```

**Line by line**

| Code | Meaning |
|---|---|
| `scores = [0.9, 0.2, 0.7]` | A **list**: several values in order. |
| `for s in scores:` | Take the items one at a time and call the current one `s`. |
| `doubled.append(s * 2)` | Add a new item to the end of the list. |
| `[s * 2 for s in scores]` | A **list comprehension**: the same loop on one line. Read it as "`s * 2`, for each `s` in `scores`". |

This project uses list comprehensions a lot. When one confuses you, rewrite it as the long loop.

**Change it:** make a list with only the scores above 0.5. Hint: `[s for s in scores if ...]`

### 1.2 Functions

**Type this**

```python
def is_flagged(score, threshold=0.5):
    return score >= threshold

print(is_flagged(0.7))
print(is_flagged(0.7, threshold=0.8))
```

**You should see**

```text
True
False
```

**Line by line**

| Code | Meaning |
|---|---|
| `def is_flagged(...)` | Creates a reusable recipe. Nothing runs yet. |
| `threshold=0.5` | A **default**: used when you do not give a value. |
| `return score >= threshold` | The answer handed back. `>=` gives `True` or `False`. |

### 1.3 Dictionaries and f-strings

**Type this**

```python
word_to_id = {"how": 0, "steal": 1, "bread": 2}
print(word_to_id["steal"])

p = 0.87654
print(f"P(unsafe) = {p:.2f}")
```

**You should see**

```text
1
P(unsafe) = 0.88
```

**Line by line**

| Code | Meaning |
|---|---|
| `{"how": 0, ...}` | A **dictionary**: look up a value by its name. |
| `f"...{p:.2f}"` | An **f-string**: puts a value inside text. `:.2f` means "show 2 digits after the point". |

---

## Part 2: Arrays and shapes

Models do not handle one number at a time. They handle grids of numbers. **Most errors you will ever meet in machine learning are about the shape of these
grids**, so get comfortable here.

### 2.1 Shape

**Type this**

```python
import numpy as np

X = np.array([[1, 0, 2],
              [0, 3, 1]])
print(X.shape)
print(X[0])
print(X[:, 1])
print(X.sum(axis=0))
```

**You should see**

```text
(2, 3)
[1 0 2]
[0 3]
[1 3 3]
```

**Line by line**

| Code | Meaning |
|---|---|
| `import numpy as np` | Load numpy, a library for number grids, and call it `np`. |
| `X.shape` | `(2, 3)` means 2 rows, 3 columns. In this course: **rows are prompts, columns are features**. |
| `X[0]` | Row 0. Python counts from 0. |
| `X[:, 1]` | `:` means "all rows", `1` means "column 1". |
| `X.sum(axis=0)` | Add downwards, one total per column. `axis=1` would give one total per row. |

### 2.2 The most important operation: `@`

A model often asks: *how much evidence does this prompt contain?* It multiplies each feature by a weight and adds everything up.

**Type this**

```python
weights = np.array([0.5, -1.0, 2.0])

by_hand = 1 * 0.5 + 0 * -1.0 + 2 * 2.0
print(by_hand)

print(X @ weights)
```

**You should see**

```text
4.5
[ 4.5 -1. ]
```

**Line by line**

| Code | Meaning |
|---|---|
| `by_hand = ...` | Multiply each number in row 0 by its weight, then add. This is called a **dot product**. |
| `X @ weights` | Does the same for **every row at once**. The first result equals `by_hand`. |

**The shape rule:** `(2, 3) @ (3,)` works because the inner numbers match: 3 features, 3 weights. The result has one number per row.

**Change it:** give `weights` only two numbers and run it. Read the error. You have just met the most common error in machine learning.

---

## Part 3: When you get an error

Errors are normal, including for experts. Read them **from the bottom up**:

```
Traceback (most recent call last):
  File "practice.py", line 12, in <module>      <- where it happened
    print(X @ weights)                          <- the line that failed
ValueError: matmul: ... size 2 is different from 3   <- what went wrong. Read this first
```

| Error | Usual cause |
|---|---|
| `NameError: name 'X' is not defined` | You skipped a block, or made a typing mistake in the name. |
| `IndentationError` | The spaces at the start of a line do not line up. Use 4 per level. |
| `ModuleNotFoundError` | The library is not installed, or `.venv` is not active. |
| `ValueError` about size or shape | Two grids do not fit. Print both `.shape` values. |

When you are lost, print things: `print(X.shape)`, `print(X)`, `print(type(X))`. Everyone does this.

## Ready?

You can start if you can answer these:

<details>
<summary>What does <code>[len(w) for w in ["a", "car"]]</code> give?</summary>

`[1, 3]`: the length of each word.

</details>

<details>
<summary>X has shape (100, 5). What shape must the weights have for <code>X @ weights</code>, and how many numbers come out?</summary>

The weights need 5 numbers, one per feature. 100 numbers come out, one per prompt.

</details>

---

[All modules](../README.md#modules) · [Module 1: From text to data →](01-from-text-to-data.md)
