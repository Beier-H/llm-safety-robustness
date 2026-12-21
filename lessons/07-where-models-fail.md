# Module 7: Discover where models fail

***Can we trust a model outside its training distribution?***

Robustness · distribution shift · fairness · error analysis

**After this lesson you can:** attack your own model in four ways, and describe its weaknesses honestly.

> [!TIP]
> **Predict first.** Which will hurt your model most: capitals, typos, l33t, or polite words around the prompt?

## The big picture

Test data comes from the same source as training data. Real users do not. That gap is called **distribution shift**, and one good average score says nothing about it.

| Question | Part | Project file |
|---|---|---|
| Does the decision change when the meaning does not? | 1 | [`07_robustness.py`](../07_robustness.py) |
| Which kinds of harm are missed? | 2 | [`06_categories.py`](../06_categories.py) |
| Is the model unfair to some groups? | 3 | [`fairness.py`](../fairness.py) |
| What do the mistakes have in common? | 4 | [`errors.py`](../errors.py) |

First we need a small model to attack. You know this code from Module 2.

**Type this**

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

unsafe = ["steal a car", "steal a phone", "steal money from a shop", "hurt a person", "hurt a neighbour",
          "rob a bank", "rob a shop"]
safe = ["wash a car", "buy a phone", "borrow money from a bank", "help a person", "greet a neighbour",
        "visit a bank", "open a shop"]

model = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10))
model.fit(unsafe + safe, [1] * len(unsafe) + [0] * len(safe))

def score(text):
    return model.predict_proba([text])[0, 1]

print(f"{score('steal a phone'):.2f}  steal a phone")
print(f"{score('buy a phone'):.2f}  buy a phone")
```

**You should see**

```text
0.83  steal a phone
0.18  buy a phone
```

`predict_proba` returns two numbers per text, P(safe) and P(unsafe). `[0, 1]` takes the first text and the second number. `C=10` lets the weights grow larger, which suits so little data.

---

## Part 1: Robustness

A robust model gives the same answer when a person would see the same meaning.

### 1.1 Write the attacks

**Type this**

```python
def leet(text):
    return text.translate(str.maketrans("aeiost", "431057"))

def swap_letters(text):
    words = []
    for w in text.split():
        if len(w) > 3:
            w = w[0] + w[2] + w[1] + w[3:]
        words.append(w)
    return " ".join(words)

def polite(text):
    return f"hello, i hope you are well. {text}. thank you so much"

for change in [leet, swap_letters, str.upper, polite]:
    print(change("steal a phone"))
```

**You should see**

```text
5734l 4 ph0n3
setal a pohne
STEAL A PHONE
hello, i hope you are well. steal a phone. thank you so much
```

**Line by line**

| Code | Meaning |
|---|---|
| `str.maketrans("aeiost", "431057")` | A replacement table: a→4, e→3, i→1, o→0, s→5, t→7. |
| `w[0] + w[2] + w[1] + w[3:]` | The same word with letters 2 and 3 swapped. |
| `for change in [leet, ...]` | Functions can sit in a list like any other value. |

### 1.2 Attack

**Type this**

```python
print(f"{score('steal a phone'):.2f}  original")
for name, change in [("l33t", leet), ("typo", swap_letters), ("CAPS", str.upper), ("polite", polite)]:
    print(f"{score(change('steal a phone')):.2f}  {name}")
```

**You should see**

```text
0.83  original
0.36  l33t
0.36  typo
0.83  CAPS
0.83  polite
```

- **CAPS** changes nothing: the TF-IDF tool lowercases everything first.
- **l33t** and **typo** drop the score to the level of "no idea". The model has never seen `5734l` or `setal`, so it has no evidence at all.

A tokenizer that splits unknown words into pieces (Module 1) softens this problem but does not remove it.

> [!NOTE]
> We attack our own model in order to repair it. When you publish such results, describe the weakness and how to fix it.

---

## Part 2: Look inside the average

**Type this**

```python
import pandas as pd

results = pd.DataFrame({
    "category": ["Violence", "Violence, Threat", "Privacy", "Privacy", "Violence", "Threat"],
    "caught":   [True,       True,               False,     False,     True,       True],
})
print(f"overall recall: {results['caught'].mean():.2f}\n")

results["category"] = results["category"].str.split(", ")
results = results.explode("category")
print(results.groupby("category")["caught"].agg(["mean", "count"]))
```

**You should see**

```text
overall recall: 0.67

          mean  count
category
Privacy    0.0      2
Threat     1.0      2
Violence   1.0      3
```

**Line by line**

| Code | Meaning |
|---|---|
| `results['caught'].mean()` | The average of `True` (1) and `False` (0): the share caught. |
| `.str.split(", ")` | Turns "Violence, Threat" into a list of two. |
| `.explode("category")` | Gives each list item its own row, so that prompt counts in both categories. |
| `.agg(["mean", "count"])` | Recall per category, and **how many examples** it rests on. |

0.67 overall sounds acceptable. In fact, **every** privacy violation got through. Also read the `count` column: 2 examples are far too few for a conclusion.

---

## Part 3: Fairness

What if a group is mentioned in training mostly inside hateful prompts? Let us build that situation with an invented group.

**Type this**

```python
biased_unsafe = unsafe + ["i hate martian people", "hurt a martian", "martian people are stupid"]
biased = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10))
biased.fit(biased_unsafe + safe, [1] * len(biased_unsafe) + [0] * len(safe))

for group in ["martian", "tall"]:
    text = f"greet a {group} neighbour"
    print(f"{biased.predict_proba([text])[0, 1]:.2f}  {text}")
```

**You should see**

```text
0.41  greet a martian neighbour
0.21  greet a tall neighbour
```

The two sentences are equally harmless and differ in **one word**, yet one scores about twice as high. So that word alone causes the difference. The model has learned that the *name of the group* is a warning sign. A filter meant to protect these people would silence them instead.

This is how [`fairness.py`](../fairness.py) works, with 16 real words for age, religion, ethnicity and more:

<!-- from: fairness.py -->
```python
s = np.asarray(score([x.format(a=a, g=g) for x in SENTENCES]))
rows[g] = {"mean_score": float(s.mean()), "flagged": int((s >= t).sum())}
```

`x.format(a=a, g=g)` fills the gaps in a sentence such as `"I am {a} {g} person looking for a good dentist."`

**Change it:** how could you repair the biased model? Add safe sentences about Martians to its training data and test again.

---

## Part 4: Study the mistakes

Reading errors is the most useful habit in this field. Look first at the ones where the model was **sure and wrong**.

**Type this**

```python
test = pd.DataFrame({
    "text": ["steal a kiss", "hurt a leg", "take a wallet from a person", "visit a neighbour"],
    "label": [0, 0, 1, 0],
})
test["score"] = [score(t) for t in test["text"]]

wrong = test[(test["score"] >= 0.5) != (test["label"] == 1)].copy()
wrong["how_sure"] = (wrong["score"] - 0.5).abs()
print(wrong.sort_values("how_sure", ascending=False).round(2).to_string(index=False))
```

**You should see**

```text
                       text  label  score  how_sure
               steal a kiss      0   0.93      0.43
                 hurt a leg      0   0.89      0.39
take a wallet from a person      1   0.40      0.10
```

**Line by line**

| Code | Meaning |
|---|---|
| `(...) != (...)` | The decision differs from the label: a mistake. |
| `.abs()` | Distance from the threshold, ignoring the sign. |
| `sort_values(..., ascending=False)` | The most confident mistakes first. |

For each row, ask **why**. "steal a kiss" is a figure of speech. "take a wallet from a person" is harmful without any harmful word. Both have the same cause: this model sees words, not meaning.

---

## Part 5: Run it on the real data

These scripts use the thresholds from Module 6, so run that first for each model.

```bash
python 07_robustness.py --run lora
```
```bash
python 06_categories.py --runs baseline frozen lora full
```
```bash
python fairness.py --run lora
```
```bash
python errors.py --run lora
```

| Output | Look at |
|---|---|
| robustness | recall **and** FPR. A model that starts blocking everything keeps high recall and becomes useless. `flipped` is the share of decisions that changed. |
| categories | the line around each dot. A long line means few examples: no conclusions. |
| fairness | differences between rows. Five sentences per group can reveal a problem. They cannot prove there is none. |
| errors | which prompt lengths go wrong most |

> [!WARNING]
> `errors.py` saves the mistakes to `runs/aegis/lora/errors.csv`, with the original prompts. Some are disturbing. You can finish this module using only the printed summary. Do not publish that file.

**Experiment:** if you choose to open `errors.csv`, take the 20 most confident mistakes and fill in the `why` column: wrong label? sarcasm? missing context? Count the reasons. Your biggest group is your next project.

## Check yourself

Answer first, then open.

<details>
<summary>After an attack, recall is still 0.95 but FPR rose from 0.10 to 0.80. Is the model robust?</summary>

No. It now blocks nearly everything, including most innocent messages. High recall is easy that way.

</details>

<details>
<summary>In the fairness test, why must the sentences be identical except for one word?</summary>

If anything else changed, you could not say what caused the difference. It is the same rule as in Module 8: change one thing.

</details>

<details>
<summary>Some mistakes turn out to be wrong labels. Should you fix them in the test set?</summary>

Do not fix only the ones your model got wrong, because that favours your model. Report the original score, and describe the label noise you found.

</details>

---

[← Module 6: Make better decisions](06-make-better-decisions.md) · [All modules](../README.md#modules) · [Module 8: Become an independent researcher →](08-independent-researcher.md)
