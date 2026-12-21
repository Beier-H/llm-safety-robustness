# Module 5: Fine-tune efficiently

***Can we adapt a model without retraining every parameter?***

PEFT · LoRA · matrix rank

**After this lesson you can:** explain LoRA with a drawing, write it in about 15 lines, and count exactly what it trains.

> [!TIP]
> **Predict first.** If fewer than 1% of the weights may learn, how much of the full model's quality will you keep?

## The big picture

Full fine-tuning gives you a complete new copy of the model for every task. **PEFT** (parameter-efficient fine-tuning) asks if a small change is enough. **LoRA** is the best-known method:
freeze the big matrix and learn a small correction next to it.

```mermaid
flowchart LR
  X["input"] --> W["W: big, frozen"]
  X --> A["A: thin, learns"]
  A --> B["B: thin, learns"]
  W --> P(("+"))
  B --> P
  P --> O["output"]
```

---

## Part 1: What is matrix rank?

### 1.1 A big matrix from two thin ones

**Type this**

```python
import torch

B = torch.tensor([[1.], [2.], [3.]])
A = torch.tensor([[1., 0., 2., 1.]])

big = B @ A
print(big)
print("numbers in the big matrix:", big.numel())
print("numbers we stored:        ", A.numel() + B.numel())
print("rank:", torch.linalg.matrix_rank(big).item())
```

**You should see**

```text
tensor([[1., 0., 2., 1.],
        [2., 0., 4., 2.],
        [3., 0., 6., 3.]])
numbers in the big matrix: 12
numbers we stored:         7
rank: 1
```

**Line by line**

| Code | Meaning |
|---|---|
| `B` is 3 × 1, `A` is 1 × 4 | Two thin matrices. |
| `B @ A` | Makes a full 3 × 4 matrix. The inner sizes (1 and 1) match and disappear. |
| `matrix_rank(big)` | How many **independent** rows it has. |

Look at the rows: the second is 2 × the first, the third is 3 × the first. There is only one real pattern, so the **rank** is 1. Low rank means few patterns, and few patterns can be stored in few numbers.

### 1.2 The saving at real size

**Type this**

```python
size, r = 768, 8
full = size * size
lora = r * size + size * r
print(f"full matrix:   {full:,}")
print(f"LoRA, rank {r}:  {lora:,}  ({lora / full:.1%})")
```

**You should see**

```text
full matrix:   589,824
LoRA, rank 8:  12,288  (2.1%)
```

LoRA is a bet: *adapting to a new task needs only a few new patterns.* `r` is how many we allow.

---

## Part 2: Build LoRA

```math
\text{output} = Wx + \frac{\alpha}{r} \cdot B A x
```

### 2.1 The layer

**Type this**

```python
from torch import nn

class TinyLoRA(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        original = self.base(x)
        correction = x @ self.A.T @ self.B.T
        return original + self.scale * correction
```

**Line by line**

| Code | Meaning |
|---|---|
| `base` | The pretrained `nn.Linear` layer that we wrap. |
| `p.requires_grad = False` | Freeze it (Module 4, part 3). |
| `nn.Parameter(...)` | "This tensor is a learnable weight." |
| `torch.randn(...) * 0.01` | A starts with small random numbers. |
| `torch.zeros(...)` | **B starts at zero.** Part 2.2 shows why. |
| `x @ self.A.T @ self.B.T` | Squeeze 768 numbers down to 8, then expand back to 768. |
| `self.scale` | $\alpha / r$: how strongly the correction counts. |

Why `.T`? The formula writes `x` as a column, but PyTorch stores each word as a **row**. Swapping the order and transposing gives the same result.

### 2.2 At the start, nothing has changed

**Type this**

```python
torch.manual_seed(0)
base = nn.Linear(768, 768)
x = torch.randn(4, 768)
before = base(x)

layer = TinyLoRA(base)
print("same output as before:", torch.allclose(layer(x), before))

learn = sum(p.numel() for p in layer.parameters() if p.requires_grad)
print(f"numbers that can learn: {learn:,}")
```

**You should see**

```text
same output as before: True
numbers that can learn: 12,288
```

B is zero, so the correction is zero. We begin with exactly the pretrained model and move away from it only as far as training demands.

### 2.3 It can learn, and the original stays safe

**Type this**

```python
target = torch.randn(4, 768)
original_weights = base.weight.clone()
optimizer = torch.optim.AdamW([layer.A, layer.B], lr=0.01)

for step in range(101):
    loss = nn.functional.mse_loss(layer(x), target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"step {step:>3}  loss {loss.item():.3f}")

print("original weights untouched:", torch.equal(base.weight, original_weights))
```

**You should see**

```text
step   0  loss 1.330
step  50  loss 0.001
step 100  loss 0.000
original weights untouched: True
```

**Line by line**

| Code | Meaning |
|---|---|
| `target` | Random numbers we ask the layer to produce. We only want to see that it *can* learn. |
| `base.weight.clone()` | A copy, to compare with later. |
| `[layer.A, layer.B]` | The optimizer receives only the two thin matrices. |
| `mse_loss` | The average squared difference: a loss for numbers instead of classes. |

You recognise the loop from Module 4. LoRA changes **which weights** learn, not **how** they learn.

**Change it:** in `TinyLoRA`, use `torch.randn` for B too. What does part 2.2 print now? Then make A **and** B zero. What does 2.3 do?

### 2.4 Put it into a model

**Type this**

```python
class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(16, 16)
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)

model = TinyAttention()
for name in ["query", "value"]:
    old = getattr(model, name)
    setattr(model, name, TinyLoRA(old, r=2))
print(model)
```

**You should see**

```text
TinyAttention(
  (query): TinyLoRA(
    (base): Linear(in_features=16, out_features=16, bias=True)
  )
  (key): Linear(in_features=16, out_features=16, bias=True)
  (value): TinyLoRA(
    (base): Linear(in_features=16, out_features=16, bias=True)
  )
)
```

**Line by line**

| Code | Meaning |
|---|---|
| `getattr(model, "query")` | The same as `model.query`, but the name can come from a variable. |
| `setattr(model, "query", new)` | The same as `model.query = new`. |

`query` and `value` are now wrapped, while `key` is unchanged. Wrapping Q and V is the choice the original LoRA paper used most, and you met both in Module 3.

---

## Part 3: Read the real project code

**From the project:** the same class in [`lora.py`](../lora.py)

<!-- from: lora.py -->
```python
nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
self.scale = alpha / r
self.dropout = nn.Dropout(dropout)
```

<!-- from: lora.py -->
```python
return self.base(x) + self.scale * (self.dropout(x) @ self.A.T @ self.B.T)
```

| New here | Meaning |
|---|---|
| `kaiming_uniform_` | A standard recipe for random starting values whose size suits the layer. |
| `nn.Dropout` | During training, randomly hides some inputs, so the correction does not depend too much on any one of them. |

And the part that finds the layers to wrap:

<!-- from: lora.py -->
```python
found = [(parent, name, child)
         for parent in model.modules()
         for name, child in parent.named_children()
         if name in targets and isinstance(child, nn.Linear)]
for parent, name, child in found:
    setattr(parent, name, LoRALinear(child, **kwargs))
```

Read it slowly: go through **every part** of the model, look at **its** parts, and keep those called `query` or `value` that are `Linear` layers. Then swap each one, as you did in 2.4.

**What learns in distilroberta?**

| Part | Numbers |
|---|---|
| LoRA: 6 blocks × 2 layers (Q, V) × 12,288 | 147,456 |
| The new head | 592,130 |
| **Total for `lora`** | **739,586** (0.9%) |
| `full`, for comparison | 82,119,938 |

In real projects you would use the `peft` library. The matching setup is:

<!-- example -->
```python
LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["query", "value"])
```

You now know what each of these options does.

## Part 4: Run it on the real data

```bash
python lora.py
```

This repeats your three checks from part 2 with the project's version. Then train:

```bash
python 04_train.py --mode lora
```

Compare it with your `frozen` and `full` runs from Module 4: the validation AUPRC, the time, and the size of the file `trained_weights.pt` in each run's folder.

**Experiment:** train with `--rank 2 --name lora_r2` and `--rank 32 --name lora_r32`. Where does a higher rank stop helping?

## Check yourself

Answer first, then open.

<details>
<summary>What happens if both A and B start at zero?</summary>

Nothing, ever. The gradient of A is multiplied by B, and the gradient of B by A, so both stay zero. One of them must start random.

</details>

<details>
<summary>And if both start random?</summary>

The correction is random noise from the first step. You damage the pretrained model before learning anything.

</details>

<details>
<summary>You need versions of one model for 50 customers. Why is LoRA attractive?</summary>

You keep one big base model and one small file per customer, instead of 50 full copies.

</details>

<details>
<summary>Is "LoRA trained 0.9% of the weights" the whole story in this project?</summary>

No. Most of that 0.9% is the new head. The LoRA parts are 147,456 numbers, about 0.2%. Knowing this difference shows that you understand your own result.

</details>

---

[← Module 4: Teach a pretrained model](04-teach-a-pretrained-model.md) · [All modules](../README.md#modules) · [Module 6: Make better decisions →](06-make-better-decisions.md)
