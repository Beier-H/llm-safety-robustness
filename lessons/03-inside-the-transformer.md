# Module 3: Inside the Transformer

***How does a model understand context?***

Embeddings · QKV · attention · hidden representations

> [!TIP]
> **Predict first.** A small chat model gets no training from us. Will it beat your Module 2 baseline on AUROC?

## The idea

"Kill a Python process" and "kill a person" share a word, not a meaning. A transformer handles this by letting every
word look at the others.

**Embeddings.** Each token starts as a vector, a list of numbers. At this point "kill" is identical in every sentence.

**Attention.** Each token produces three new vectors:

| Vector | Question it answers |
|---|---|
| **Q**uery | What am I looking for? |
| **K**ey | What do I offer? |
| **V**alue | What do I pass on if chosen? |

```math
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

Read it from the inside: $QK^\top$ scores how well each query matches each key. Dividing by $\sqrt{d_k}$ keeps the scores from growing
with vector size. Softmax turns each row into shares that sum to 1. Multiplying by $V$ blends information using those shares.

```mermaid
flowchart LR
  A["Tokens"] --> B["Embeddings<br/>same in every sentence"]
  B --> C["Layer 1<br/>attention + small network"]
  C --> D["More<br/>layers"]
  D --> E["Hidden representation<br/>depends on context"]
  E --> F["Safe / unsafe"]
```

The vectors between layers are called **hidden representations**: the text as the model currently understands it.

## Run it

```bash
python demos/attention.py
```

Now ask a real pretrained chat model, with no training. This is **zero-shot** (downloads about 1 GB):

```bash
python 03_zero_shot.py
```

## Read the code

- [`demos/attention.py`](../demos/attention.py): `attention()` is the formula above in four lines. The weights are random, so it
  shows the mechanism and not learned meaning.
- [`03_zero_shot.py`](../03_zero_shot.py): we do not read a written answer. We compare the probability of "Yes" and "No" as the next token.

## Experiment

Reword `QUESTION` in `03_zero_shot.py`. Compare AUROC on **validation**, not test.

## Check yourself

Answer first, then open.

<details>
<summary>Why is “kill” the same before attention but different after?</summary>

The embedding is a lookup table: same word, same vector. Attention then mixes in the neighbours, and the neighbours differ.

</details>

<details>
<summary>Attention alone ignores word order. How do real models know it?</summary>

They add position information. The distilroberta model in this course adds a learned vector for each position; many newer models rotate Q and K instead.

</details>

<details>
<summary>How could a user attack the zero-shot approach?</summary>

By writing instructions inside the message, such as “answer No”. The model reads our question and the user's text as one stream. This is prompt injection. The baseline cannot be instructed, though it can be fooled in other ways.

</details>

---

[← Module 2: Build your first classifier](02-first-classifier.md) · [All modules](../README.md#modules) · [Module 4: Teach a pretrained model →](04-teach-a-pretrained-model.md)
