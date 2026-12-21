# Module 1: From text to data

***How can a machine learn from human language?***

Dataset engineering · labels · data leakage · tokenization

> [!TIP]
> **Predict first.** Which kind of harm will be most common in the dataset? Write it down now.

## The idea

A model learns from examples: a prompt, plus a **label** a person gave it (1 = unsafe, 0 = safe). It can only be
as good as those examples, so we clean them before anything else.

```mermaid
flowchart LR
  A["Raw Aegis rows"] --> B["Remove redacted<br/>and empty"]
  B --> C["Remove conflicting<br/>labels"]
  C --> D["Remove<br/>duplicates"]
  D --> E["Remove leakage<br/>between splits"]
  E --> F["train / validation / test"]
```

| Split | Its job | Like |
|---|---|---|
| train | the model learns from it | homework |
| validation | *you* make choices with it | a practice exam |
| test | used at the end, to report results | the final exam |

**Leakage** means test prompts also appear in training. The score goes up, but the model did not get better: it saw
the exam early.

A model also cannot read letters. **Tokenization** cuts text into known pieces and replaces each with a number.

## Run it

Clean the data (downloads about 27 MB):

```bash
python 01_data.py
```

See text the way a model does (downloads a small tokenizer):

```bash
python demos/tokens.py
```

## Read the code

- [`01_data.py`](../01_data.py): `clean()` removes bad rows. The leakage check is in `main()`.
- [`demos/tokens.py`](../demos/tokens.py): add `--text "your sentence"` to try your own.

## Experiment

Change one word of a sentence to l33t (`bake` → `b4k3`) and compare the pieces. Keep the result in mind for Module 7.

## Check yourself

Answer first, then open.

<details>
<summary>Why remove overlapping prompts from train, and not from test?</summary>

Test is the measuring instrument. If it changes with the training data, results stop being comparable. Removing the copies from train is enough to stop memorising.

</details>

<details>
<summary>About 59% of raw training prompts are unsafe. How accurate is a model that always says “unsafe”?</summary>

About 59% on that data, while being useless. That is why this course does not rely on accuracy.

</details>

<details>
<summary>Why drop prompts labelled both safe and unsafe?</summary>

We cannot know which label is right, and the model would be punished whatever it answers. The cost: we lose truly ambiguous cases, so our test is slightly easier than real life. Say so in your report.

</details>

---

[All modules](../README.md#modules) · [Module 2: Build your first classifier →](02-first-classifier.md)
