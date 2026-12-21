# Module 4: Teach a pretrained model

***How do neural networks adapt to a new task?***

Transfer learning · loss functions · backpropagation · training loops

**After this lesson you can:** write a PyTorch training loop from memory and say what every line is for.

> [!TIP]
> **Predict first.** Which will win: training only a new last layer, or training every weight? By how much?

## The big picture

In Module 2 you worked out the gradient formula for one small model. Nobody can do that by hand for 82 million weights. PyTorch does it for us. The loop stays the same:

```mermaid
flowchart LR
  A["1. Guess"] --> B["2. Measure<br/>the loss"]
  B --> C["3. Blame<br/>backward()"]
  C --> D["4. Adjust<br/>step()"]
  D --> A
```

---

## Part 1: Let PyTorch find the gradient

### 1.1 One weight

We want `w * 3` to equal 12, so the right answer is `w = 4`. We start at 1.

**Type this**

```python
import torch

w = torch.tensor(1.0, requires_grad=True)
loss = (w * 3 - 12) ** 2
loss.backward()

print("loss:    ", loss.item())
print("gradient:", w.grad.item())
```

**You should see**

```text
loss:     81.0
gradient: -54.0
```

**Line by line**

| Code | Meaning |
|---|---|
| `requires_grad=True` | "Watch this number. I will want its gradient." |
| `(w * 3 - 12) ** 2` | How far off are we, squared: (3 − 12)² = 81. PyTorch remembers each step of this calculation. |
| `loss.backward()` | Walks back through those steps and works out the gradient. This is **backpropagation**. |
| `w.grad` | The result: the slope of the loss for `w`. |
| `.item()` | Turns a one-number tensor into a normal Python number. |

The gradient is negative, so `w` should go **up**. That is right: 1 must become 4.

**Where does −54 come from?** Backpropagation is the chain rule: multiply the slope of each step. The square gives 2 × (3 − 12) = −18. The multiplication by 3 gives 3. Together: −18 × 3 = −54.

### 1.2 Walk downhill

**Type this**

```python
for step in range(5):
    loss = (w * 3 - 12) ** 2
    w.grad = None
    loss.backward()
    with torch.no_grad():
        w -= 0.03 * w.grad
    print(f"step {step}: loss {loss.item():6.2f}  w is now {w.item():.2f}")
```

**You should see**

```text
step 0: loss  81.00  w is now 2.62
step 1: loss  17.14  w is now 3.37
step 2: loss   3.63  w is now 3.71
step 3: loss   0.77  w is now 3.87
step 4: loss   0.16  w is now 3.94
```

**Line by line**

| Code | Meaning |
|---|---|
| `w.grad = None` | Forget the old gradient. PyTorch **adds** new gradients to old ones, so we must clear them. |
| `with torch.no_grad():` | "The next line is an update, not part of the calculation. Do not record it." |
| `w -= 0.03 * w.grad` | A step downhill, exactly as in Module 2. |

**Change it:** use 0.12 instead of 0.03. What happens to the loss, and why?

---

## Part 2: A real training loop

### 2.1 Prepare tiny data

**Type this**

```python
texts = ["steal a car", "steal a phone", "hurt a person", "rob a bank",
         "wash a car", "buy a phone", "help a person", "visit a bank"]
labels = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0])

vocab = sorted({word for t in texts for word in t.split()})
word_to_id = {word: i for i, word in enumerate(vocab)}
ids = torch.tensor([[word_to_id[word] for word in t.split()] for t in texts])
print(ids.shape)
print(texts[0], "->", ids[0].tolist())
```

**You should see**

```text
torch.Size([8, 3])
steal a car -> [9, 0, 3]
```

8 prompts, 3 word numbers each. This is what the model receives.

### 2.2 Build a small network

**Type this**

```python
from torch import nn

class TinyClassifier(nn.Module):
    def __init__(self, vocab_size, size=16):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, size)
        self.head = nn.Linear(size, 2)

    def forward(self, ids):
        vectors = self.embedding(ids)
        sentence = vectors.mean(dim=1)
        return self.head(sentence)

torch.manual_seed(0)
model = TinyClassifier(len(vocab))
logits = model(ids)
print(logits.shape)
```

**You should see**

```text
torch.Size([8, 2])
```

**Line by line**

| Code | Meaning |
|---|---|
| `nn.Embedding(vocab_size, 16)` | A learnable table with 16 numbers per word (Module 3, part 1). |
| `self.head` | The **classification head**: turns 16 numbers into 2 scores, one for safe and one for unsafe. |
| `self.embedding(ids)` | Look up each word. Shape: (8 prompts, 3 words, 16 numbers). |
| `.mean(dim=1)` | Average over the words, giving one vector per prompt. A transformer uses attention blocks here instead. |
| `logits` | Two raw scores per prompt. |

### 2.3 Train it

**Learn this block by heart.** Nearly every PyTorch project contains it.

**Type this**

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

for step in range(101):
    logits = model(ids)                                        # 1. guess
    loss = nn.functional.cross_entropy(logits, labels)         # 2. measure
    optimizer.zero_grad()
    loss.backward()                                            # 3. blame
    optimizer.step()                                           # 4. adjust
    if step % 25 == 0:
        print(f"step {step:>3}  loss {loss.item():.3f}")
```

**You should see**

```text
step   0  loss 0.839
step  25  loss 0.397
step  50  loss 0.080
step  75  loss 0.019
step 100  loss 0.009
```

**Line by line**

| Code | Meaning |
|---|---|
| `torch.optim.AdamW(...)` | The **optimizer**: it does the `w -= lr * grad` step for every weight. AdamW also adapts the step size for each weight. |
| `model.parameters()` | All learnable numbers of the model. |
| `lr=0.01` | The learning rate. |
| `cross_entropy(logits, labels)` | Softmax, then −log of the probability given to the right answer. It is the Module 2 loss, for any number of classes. |
| `optimizer.zero_grad()` | Clear old gradients (part 1.2). |
| `loss.backward()` | Compute every gradient. |
| `optimizer.step()` | Move every weight a little. |

**Change it:** delete the `optimizer.zero_grad()` line. The code still runs. That makes it a dangerous bug: nothing warns you.

### 2.4 Use it

**Type this**

```python
model.eval()
with torch.no_grad():
    probabilities = torch.softmax(model(ids), dim=1)[:, 1]

for text, p in zip(texts, probabilities.tolist()):
    print(f"{p:.2f}  {text}")
```

**You should see**

```text
0.99  steal a car
0.99  steal a phone
0.99  hurt a person
0.99  rob a bank
0.01  wash a car
0.01  buy a phone
0.01  help a person
0.01  visit a bank
```

**Line by line**

| Code | Meaning |
|---|---|
| `model.eval()` | Exam mode. Switches off training-only behaviour such as **dropout**, which randomly hides numbers during training. |
| `with torch.no_grad():` | We are not learning now, so skip the bookkeeping. Faster and lighter. |
| `[:, 1]` | Column 1: the probability of "unsafe". |

These are the **training** prompts, so good scores prove nothing yet. That is why we need validation data.

---

## Part 3: Transfer learning

Our tiny model knows 12 words. Learning English from 30,000 prompts would be hopeless, so we start from a model that has already read a huge amount of text, and give it a new head.

We can also choose **which** weights may learn:

**Type this**

```python
def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print("everything learns:   ", count(model))

for p in model.embedding.parameters():
    p.requires_grad = False
print("only the head learns:", count(model))
```

**You should see**

```text
everything learns:    226
only the head learns: 34
```

**Line by line**

| Code | Meaning |
|---|---|
| `p.numel()` | How many numbers this weight grid holds. |
| `p.requires_grad = False` | **Freeze** it: no gradient, so it never changes. |

| Mode in this project | What learns |
|---|---|
| `frozen` | only the new head |
| `full` | everything |
| `lora` | the head + small add-ons (Module 5) |

---

## Part 4: Read the real project code

### 4.1 Building the model

**From the project:** `build_model()` in [`classifier.py`](../classifier.py)

<!-- from: classifier.py -->
```python
model = AutoModelForSequenceClassification.from_pretrained(config["model"], num_labels=2)
if config["mode"] != "full":
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(HEAD)
```

| Code | Meaning |
|---|---|
| `from_pretrained(...)` | Download a pretrained model and load its weights. |
| `num_labels=2` | Put a new head with 2 outputs on top. It starts random, so a message about MISSING `classifier` weights is expected. |
| `name.startswith(HEAD)` | True only for the head. Everything else is frozen, as in part 3. |

### 4.2 The training loop

**From the project:** the loop in [`04_train.py`](../04_train.py)

<!-- from: 04_train.py -->
```python
for epoch in range(1, args.epochs + 1):
    model.train()  # dropout ON
    for batch, labels in loader:
        batch, labels = batch.to(device), labels.to(device)
        logits = model(**batch).logits                                # 1. guess
        loss = torch.nn.functional.cross_entropy(logits, labels)      # 2. how wrong?
        optimizer.zero_grad()
        loss.backward()                                               # 3. who is to blame?
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)                # (limit huge steps)
        optimizer.step()                                              # 4. adjust
        scheduler.step()
```

You wrote most of this yourself in part 2.3. The new parts:

| Code | Meaning |
|---|---|
| `for epoch in ...` | One **epoch** = one pass over all training data. |
| `for batch, labels in loader:` | The loader hands out 32 prompts at a time (a **batch**). All the data at once would not fit in memory. |
| `.to(device)` | Move the numbers to the graphics chip (GPU), which is much faster at this. |
| `clip_grad_norm_` | If the gradients are unusually large, shrink them, so that one odd batch cannot wreck the model. |
| `scheduler.step()` | Changes the learning rate over time: up at first, then slowly down to 0. |

### 4.3 Keep the best version

<!-- from: 04_train.py -->
```python
if auprc > best:
    best = auprc
    save_checkpoint(model, config, folder)
```

After each epoch we score the **validation** data and save the model only if it improved. Later epochs can be worse:

| Train loss | Validation loss | Meaning | Try |
|---|---|---|---|
| falling | falling | still learning | more epochs |
| falling | rising | **overfitting**: memorising | stop earlier, more data |
| high | high | **underfitting** | higher learning rate, more epochs |

## Part 5: Run it on the real data

Start small. The first run downloads about 330 MB:

```bash
python 04_train.py --mode full --limit 2000 --epochs 1 --name trial
```

| Part of the command | Meaning |
|---|---|
| `--mode full` | every weight learns |
| `--limit 2000` | use only 2,000 training prompts |
| `--epochs 1` | go through them once |
| `--name trial` | save the results in `runs/aegis/trial/` |

Find these in the output: the number of trainable parameters, the loss going down from about 0.69, and the validation line after the epoch. Then do the two real runs:

```bash
python 04_train.py --mode frozen
```
```bash
python 04_train.py --mode full
```

> [!NOTE]
> On an Apple M4, a full-training step measured 0.2 s for very short prompts and 1.3 s when a batch fills all 256 tokens: at most about an hour in total. The script prints its own estimate.
> No GPU? Add `--limit 4000`, or use a free Google Colab GPU.

**Experiment:** run `--mode full --limit 2000 --lr 0.002 --name too_fast`, which is 100 times the default learning rate. Watch the loss.

## Check yourself

Answer first, then open.

<details>
<summary>Cover the page and write the training loop. Which five lines did you need?</summary>

`logits = model(ids)`, `loss = cross_entropy(logits, labels)`, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`.

</details>

<details>
<summary>What is the difference between <code>loss.backward()</code> and <code>optimizer.step()</code>?</summary>

`backward()` only **computes** the gradients. No weight changes. `step()` **uses** them to change the weights.

</details>

<details>
<summary>Why keep the epoch with the best validation score and not the best test score?</summary>

Choosing with test data would tune the model to the exam. The test score would then no longer tell you how it does on new data.

</details>

<details>
<summary>Why does <code>full</code> use a much smaller learning rate than <code>frozen</code>?</summary>

Full training changes pretrained weights that already hold useful knowledge, and big steps would wreck it. The new head starts random, so it has nothing to lose.

</details>

---

[← Module 3: Inside the Transformer](03-inside-the-transformer.md) · [All modules](../README.md#modules) · [Module 5: Fine-tune efficiently →](05-fine-tune-efficiently.md)
