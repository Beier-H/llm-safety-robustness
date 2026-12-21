# Module 5: Fine-tune efficiently

***Can we adapt a model without retraining every parameter?***

PEFT · LoRA · matrix rank

> [!TIP]
> **Predict first.** If fewer than 1% of the weights may learn, how much of the full model's quality will you keep?

## The idea

Full fine-tuning stores a complete new copy of the model for every task. **PEFT** (parameter-efficient fine-tuning) asks if a
small change is enough. **LoRA** is the best-known method.

Leave the pretrained matrix $W$ frozen and learn a correction made of two thin matrices:

```math
\text{output} = Wx + \frac{\alpha}{r}\, B A x
```

**Matrix rank** is the number of independent directions a matrix can act in. $BA$ has rank at most $r$, so LoRA is a bet: *adapting to a new
task needs only a few new directions.*

| | Shape | Numbers |
|---|---|---|
| $W$, frozen | 768 × 768 | 589,824 |
| $A$, learned | 8 × 768 | 6,144 |
| $B$, learned | 768 × 8 | 6,144 |

$B$ starts at zero, so at step 0 the model behaves exactly like the pretrained one.

| Mode | What learns | Trainable weights (distilroberta) |
|---|---|---|
| `frozen` | the head | 592,130 |
| `lora` | the head + 12 adapted layers | 739,586 (0.9%) |
| `full` | everything | 82,119,938 |

## Run it

```bash
python lora.py
```
```bash
python 04_train.py --mode lora
```

## Read the code

- [`lora.py`](../lora.py): `LoRALinear` is the whole method. `add_lora()` swaps it into the attention layers, on the Q and V of Module 3.

In real projects you would use the `peft` library. The matching setup is:

```python
LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["query", "value"])
```

## Experiment

Train `--rank 2 --name lora_r2` and `--rank 32 --name lora_r32`. Where does a higher rank stop helping?

## Check yourself

Answer first, then open.

<details>
<summary>What happens if both A and B start at zero?</summary>

Nothing, ever. The gradient of A is multiplied by B and the gradient of B by A, so both stay zero. One of them must start random.

</details>

<details>
<summary>What if B starts random instead?</summary>

The correction is random noise from the first step, so you damage the pretrained model before learning. Try it: check 1 in <code>lora.py</code> turns False.

</details>

<details>
<summary>How many trainable weights are in the LoRA adapters themselves?</summary>

147,456, which is 12 layers × 12,288. The other 592,130 belong to the head. Being exact about this will impress people more than a bare “0.9%”.

</details>

<details>
<summary>Compare the sizes of <code>trained_weights.pt</code> in the lora and full folders. Why does it matter?</summary>

With LoRA you can keep one base model and a small file per task or customer, and swap them.

</details>

---

[← Module 4: Teach a pretrained model](04-teach-a-pretrained-model.md) · [All modules](../README.md#modules) · [Module 6: Make better decisions →](06-make-better-decisions.md)
