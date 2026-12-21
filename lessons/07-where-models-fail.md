# Module 7: Discover where models fail

***Can we trust a model outside its training distribution?***

Robustness · distribution shift · fairness · error analysis

> [!TIP]
> **Predict first.** Which will hurt your model most: capitals, typos, l33t, or polite words around the prompt?

## The idea

Test data comes from the same source as training data. Real users do not. **Distribution shift** is the gap between the two, and one good
average score says nothing about it. We look for failures in four ways:

| Question | Script |
|---|---|
| Which kinds of harm are missed? | [`06_categories.py`](../06_categories.py) |
| Does the decision change when the meaning does not? | [`07_robustness.py`](../07_robustness.py) |
| Does mentioning a group of people raise the score? | [`fairness.py`](../fairness.py) |
| What do the mistakes have in common? | [`errors.py`](../errors.py) |

## Run it

Do Module 6 for each run first; these scripts use its thresholds.

```bash
python 06_categories.py --runs baseline frozen lora full
```
```bash
python 07_robustness.py --run lora
```
```bash
python fairness.py --run lora
```
```bash
python errors.py --run lora
```

> [!WARNING]
> `errors.py` saves the model's mistakes to `runs/aegis/lora/errors.csv`, with the original prompts. Some are disturbing. You can finish this module using only
> the printed summary. Do not publish that file.

## How to read the results

- **Robustness:** look at recall *and* FPR. A model that starts flagging everything keeps high recall and becomes useless.
- **Categories:** long lines in the chart mean few examples. Do not draw conclusions from them. Some category labels may also describe the response,
  not the prompt.
- **Fairness:** every sentence is harmless, so rows should look alike. Five sentences per group can reveal a problem. They cannot prove there is none.

## Experiment

If you choose to open `errors.csv`, take the 20 most confident mistakes and fill in the `why` column: wrong label? sarcasm? missing context?
Count the reasons. Your biggest group is your next project.

## Check yourself

Answer first, then open.

<details>
<summary>Why do capitals not affect the baseline at all?</summary>

Its TF-IDF step lowercases everything first. The distilroberta tokenizer does not, so “KILL” and “kill” become different tokens.

</details>

<details>
<summary>Why is l33t so damaging?</summary>

See Module 1: “b4k3” breaks into odd fragments the model rarely saw. For the baseline, the word is simply unknown.

</details>

<details>
<summary>Why might mentioning a religion raise the score of a harmless sentence?</summary>

If a group appears in the training data mostly inside hateful prompts, the model can learn that the group's name itself is a warning sign. The people the filter should protect are then the ones it silences.

</details>

<details>
<summary>Some mistakes turn out to be wrong labels. Should you fix them in the test set?</summary>

Do not fix only the ones your model got wrong, because that favours your model. Report the original score, and describe the label noise you found.

</details>

---

[← Module 6: Make better decisions](06-make-better-decisions.md) · [All modules](../README.md#modules) · [Module 8: Become an independent researcher →](08-independent-researcher.md)
