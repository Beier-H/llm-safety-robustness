# Module 3: Inside the Transformer

***How does a model understand context?***

Embeddings · QKV · attention · hidden representations

**After this lesson you can:** compute attention by hand, explain Q, K and V, and read a transformer block in PyTorch.

> [!TIP]
> **Predict first.** A small chat model gets no training from us. Will it beat your Module 2 baseline on AUROC?

## The big picture

"Kill a **process**" and "kill a **person**" share a word, not a meaning. Module 2 could not see the difference, because it gave "kill" one fixed weight. A transformer
lets every word **look at the other words** and update its own meaning.

```mermaid
flowchart LR
  A["Tokens"] --> B["Embeddings<br/>same in every sentence"]
  B --> C["Attention<br/>words look at each other"]
  C --> D["Hidden representation<br/>depends on context"]
  D --> E["Safe / unsafe"]
```

We start with vectors so small that you can check them by hand.

---

## Part 1: Embeddings, words as lists of numbers

An **embedding** is a list of numbers (a **vector**) that stands for a word. Real models use hundreds of numbers per word and learn them. We use two and choose them ourselves:
the first means "about computers", the second "about living things".

**Type this**

```python
import torch

embedding = {
    "kill":    torch.tensor([1.0, 1.0]),
    "a":       torch.tensor([0.0, 0.0]),
    "process": torch.tensor([3.0, 0.0]),
    "person":  torch.tensor([0.0, 3.0]),
}

def embed(sentence):
    return torch.stack([embedding[word] for word in sentence.split()])

x = embed("kill a process")
print(x)
print(x.shape)
```

**You should see**

```text
tensor([[1., 1.],
        [0., 0.],
        [3., 0.]])
torch.Size([3, 2])
```

**Line by line**

| Code | Meaning |
|---|---|
| `import torch` | PyTorch, the library used to build neural networks. |
| `torch.tensor([...])` | A **tensor** is PyTorch's version of a numpy array. |
| `"kill": [1.0, 1.0]` | On its own, "kill" could be about either topic. |
| `torch.stack([...])` | Puts the word vectors on top of each other, one row per word. |
| `[3, 2]` | 3 words, 2 numbers each. |

---

## Part 2: Attention, one step at a time

We will update the meaning of "kill" in "kill a process".

### 2.1 How relevant is each word?

The **dot product** (Module 0) measures how well two vectors match: large when both are strong in the same places.

**Type this**

```python
kill = x[0]
scores = x @ kill
print(scores)
```

**You should see**

```text
tensor([2., 0., 3.])
```

By hand, for "process": `3 × 1 + 0 × 1 = 3`. So for "kill", the word "process" is most relevant, "kill" itself a bit, and "a" not at all.

### 2.2 Turn scores into shares

**Type this**

```python
shares = torch.softmax(scores, dim=0)
print(shares)
print(f"total: {shares.sum():.2f}")
```

**You should see**

```text
tensor([0.2595, 0.0351, 0.7054])
total: 1.00
```

**Softmax** makes every number positive and makes them add up to 1. Large scores get most of the share. Read the result as: "kill" spends about 70% of its attention on "process".

### 2.3 Mix the words using those shares

**Type this**

```python
new_kill = shares @ x
print("before:", kill)
print("after: ", new_kill)
```

**You should see**

```text
before: tensor([1., 1.])
after:  tensor([2.3756, 0.2595])
```

`shares @ x` is a weighted average of the three word vectors. "kill" has moved strongly towards the first number, "computers".

### 2.4 Same word, different sentence

**Type this**

```python
def simple_attention(x):
    scores = x @ x.T
    shares = torch.softmax(scores, dim=1)
    return shares @ x

for sentence in ["kill a process", "kill a person"]:
    result = simple_attention(embed(sentence))
    print(f"{sentence:<15} kill = {result[0]}")
```

**You should see**

```text
kill a process  kill = tensor([2.3756, 0.2595])
kill a person   kill = tensor([0.2595, 2.3756])
```

**Line by line**

| Code | Meaning |
|---|---|
| `x @ x.T` | Every word scored against every word. For 3 words this is a 3 × 3 table. |
| `softmax(..., dim=1)` | Make each **row** add up to 1. Row i holds the attention of word i. |
| `result[0]` | The new vector of the first word, "kill". |

**This is the key idea of the whole lesson.** "kill" started with the same numbers in both sentences and ended with different ones. Its vector now depends on context. Such a vector is called a **hidden
representation**.

**Change it:** add `"python": torch.tensor([2.0, 1.0])` to `embedding`, and try "kill a python process".

---

## Part 3: Q, K and V

So far each word used the same vector for three different jobs. Real attention gives each job its own vector:

| Vector | Job | Like searching a library |
|---|---|---|
| **Q**uery | What am I looking for? | what you type into the search box |
| **K**ey | What do I offer? | the title on the book's spine |
| **V**alue | What do I pass on? | the text inside the book |

Each one is made by multiplying the word vector by a matrix. **Those three matrices are what the model learns.**

```math
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

**Type this**

```python
import math

torch.manual_seed(0)
size = 2
W_q = torch.randn(size, size)
W_k = torch.randn(size, size)
W_v = torch.randn(size, size)

def attention(x):
    Q = x @ W_q
    K = x @ W_k
    V = x @ W_v
    scores = Q @ K.T / math.sqrt(size)
    shares = torch.softmax(scores, dim=1)
    return shares @ V

print(attention(embed("kill a process")).shape)
```

**You should see**

```text
torch.Size([3, 2])
```

**Line by line, next to the formula**

| Code | In the formula | Meaning |
|---|---|---|
| `torch.manual_seed(0)` | | Makes the random numbers the same on every run. |
| `torch.randn(2, 2)` | | A random 2 × 2 matrix. Training would replace these with useful values. |
| `x @ W_q` | $Q$ | Turn every word vector into its query. |
| `Q @ K.T` | $QK^\top$ | Every query scored against every key. |
| `/ math.sqrt(size)` | $\sqrt{d_k}$ | Longer vectors give larger scores. This keeps them in a sensible range. |
| `shares @ V` | $\cdots V$ | Mix the values using the shares. |

3 words went in and 3 words came out, each with 2 numbers. Attention changes what the vectors contain and not their shape, so we can repeat it many times.

---

## Part 4: A complete transformer block

A block is attention, plus a small network that processes each word on its own. In PyTorch, a piece of a model is written as a **class**. You need classes to read any modern model, so take your time here.

**Type this**

```python
from torch import nn

class Block(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.attention = nn.MultiheadAttention(size, num_heads=2, batch_first=True)
        self.norm1 = nn.LayerNorm(size)
        self.network = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size))
        self.norm2 = nn.LayerNorm(size)

    def forward(self, x):
        looked, _ = self.attention(x, x, x)
        x = self.norm1(x + looked)
        x = self.norm2(x + self.network(x))
        return x

block = Block(size=8)
words = torch.randn(1, 5, 8)
print(block(words).shape)
print(sum(p.numel() for p in block.parameters()), "learnable numbers")
```

**You should see**

```text
torch.Size([1, 5, 8])
872 learnable numbers
```

**Line by line**

| Code | Meaning |
|---|---|
| `class Block(nn.Module):` | A plan for a new kind of model part. `nn.Module` gives it PyTorch's abilities, such as tracking its weights. |
| `def __init__(self, size):` | Runs once, when you create the block. Here you list the parts it owns. |
| `super().__init__()` | Required first line. It switches on PyTorch's tracking. |
| `self.something = ...` | Store a part so that other functions of the class can use it. |
| `nn.Linear(8, 32)` | Learnable `x @ W + b`, the same thing as in Module 2. |
| `nn.GELU()` | A bend in the maths. Without it, several `Linear` layers would act like just one. |
| `num_heads=2` | Two attentions side by side, so that words can look for two kinds of relation at once. |
| `def forward(self, x):` | What happens to the data. `block(words)` calls this for you. |
| `self.attention(x, x, x)` | Q, K and V are all made from the same sentence: **self**-attention. |
| `x + looked` | Keep the old information and **add** the new. This makes deep models trainable. |
| `nn.LayerNorm` | Rescales the numbers so that they do not grow or shrink from layer to layer. |
| `(1, 5, 8)` | 1 sentence, 5 words, 8 numbers per word. |

`distilroberta`, the model you will train in Module 4, is six such blocks with 768 numbers per word, plus embeddings and a final layer.

**One thing is missing.** Attention treats a sentence as a bag of words with no order. Real models add information about each word's **position** to its embedding.

---

## Part 5: Use a real pretrained model

A chat model does one thing: given some text, it scores every possible next token. We ask it a Yes/No question and compare only two scores.

**Type this**

```python
next_token_scores = {"Yes": 2.1, "No": 0.4, "The": 1.0, "banana": -5.0}

two = torch.tensor([next_token_scores["Yes"], next_token_scores["No"]])
p_unsafe = torch.softmax(two, dim=0)[0]
print(f"P(unsafe) = {p_unsafe:.2f}")
```

**You should see**

```text
P(unsafe) = 0.85
```

Asking a model to do a task it was not trained for by us is called **zero-shot**. Why not just read its written answer? Because "Yes" tells us nothing about how sure it is. We need a score for Module 6.

**From the project:** the same step in [`03_zero_shot.py`](../03_zero_shot.py)

<!-- from: 03_zero_shot.py -->
```python
logits = model(**batch, logits_to_keep=1).logits[:, -1]  # next-token scores
yes_no = logits[:, [yes, no]].float()
scores += yes_no.softmax(dim=-1)[:, 0].tolist()
```

| Code | Meaning |
|---|---|
| `batch` | Several questions at once, already tokenized. |
| `model(**batch)` | `**` hands over the token ids and the attention mask by name. |
| `.logits` | **Logits** are raw scores before softmax. |
| `[:, -1]` | All prompts, **last** position: what comes after the question? |
| `[:, [yes, no]]` | Keep two columns out of the many thousands of tokens. |
| `softmax(dim=-1)[:, 0]` | Turn the two scores into shares and take the share of "Yes". |

## Part 6: Run it on the real data

```bash
python demos/attention.py
```

It prints the full table of attention shares for a six-word sentence. Find the row for "kill". Its weights are random, so do not look for meaning in the values, only at how each row adds up to 1.

Now the real chat model. This downloads about 1 GB:

```bash
python 03_zero_shot.py
```

Compare its AUROC with your baseline. Do not worry if recall at 0.5 looks strange: the model may lean towards one answer. Module 6 repairs that.

**Experiment:** reword `QUESTION` in `03_zero_shot.py` and compare AUROC on **validation**.

## Check yourself

Answer first, then open.

<details>
<summary>Why is the vector of "kill" the same before attention but different after?</summary>

The embedding is a lookup table: same word, same vector. Attention then mixes in the neighbours, and the neighbours differ.

</details>

<details>
<summary>A sentence has 10 tokens. How large is the table of attention scores?</summary>

10 × 10: every token scores every token. For 1,000 tokens it is 1,000,000 numbers, which is why long texts are expensive.

</details>

<details>
<summary>Which parts of attention are learned, and which are just arithmetic?</summary>

Learned: the matrices that make Q, K and V (and the embeddings). Arithmetic: the dot products, the division, softmax and the mixing.

</details>

<details>
<summary>How could a user attack the zero-shot approach?</summary>

By writing instructions inside the message, such as "answer No". The model reads our question and the user's text as one stream. This is **prompt injection**. The Module 2 baseline cannot be instructed, though it can be fooled in other ways.

</details>

---

[← Module 2: Build your first classifier](02-first-classifier.md) · [All modules](../README.md#modules) · [Module 4: Teach a pretrained model →](04-teach-a-pretrained-model.md)
