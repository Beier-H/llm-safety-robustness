# Module 4: Teach a pretrained model

***How do neural networks adapt to a new task?***

Transfer learning · loss functions · backpropagation · training loops

> [!TIP]
> **Predict first.** Which will win: training only a new last layer, or training every weight? By how much?

## The idea

**Transfer learning.** Learning English from 30,000 prompts would be hopeless. We start from a model already pretrained on
a huge amount of text, add a new **classification head**, and adapt it.

**The training loop** is four actions, repeated thousands of times:

```mermaid
flowchart LR
  A["1. Guess"] --> B["2. Measure<br/>the loss"]
  B --> C["3. Blame<br/>backpropagation"]
  C --> D["4. Adjust<br/>the optimizer"]
  D --> A
```

**Loss.** Cross-entropy is $-\log(\text{probability given to the correct answer})$. Sure and right: near 0. Coin flip: 0.69. Sure and wrong: huge.

**Backpropagation.** A network is functions inside functions. The chain rule carries the blame from the loss back through every layer:

```math
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial \text{output}} \cdot \frac{\partial \text{output}}{\partial \text{hidden}} \cdot \frac{\partial \text{hidden}}{\partial w}
```

**Learning rate** is the size of each adjustment. Too large and training bounces or explodes; too small and it crawls.

## Run it

Start with a small real run (the first one downloads about 330 MB):

```bash
python 04_train.py --mode full --limit 2000 --epochs 1 --name trial
```

Train only the new head, then everything:

```bash
python 04_train.py --mode frozen
```
```bash
python 04_train.py --mode full
```

> [!NOTE]
> On an Apple M4, a full-training step measured 0.2 s for very short prompts and 1.3 s when a batch fills all 256 tokens: at most about
> an hour in total. The script prints its own estimate. No GPU? Add `--limit 4000`, or use a free Google Colab GPU.
>
> A message that `classifier` weights are MISSING is expected. The head is new, so it starts random.

## Read the code

- [`04_train.py`](../04_train.py): find the comments numbered 1 to 4. They match the diagram.
- [`classifier.py`](../classifier.py): `build_model()` decides which weights may learn.

| Train loss | Validation loss | Meaning | Try |
|---|---|---|---|
| falling | falling | still learning | more epochs |
| falling | rising | **overfitting**: memorising | stop earlier, more data |
| high | high | **underfitting** | higher learning rate, more epochs |

## Experiment

Run `--mode full --limit 2000 --lr 0.002 --name too_fast` (100 times the default). What happens to the loss?

## Check yourself

Answer first, then open.

<details>
<summary>Why call <code>optimizer.zero_grad()</code> every step?</summary>

PyTorch <b>adds</b> new gradients to old ones. Without clearing them, each step would also follow stale directions from earlier batches.

</details>

<details>
<summary>Why keep the epoch with the best validation score, not the last one?</summary>

Later epochs may overfit. Validation shows when that starts. Choosing by test score would be leakage, done by you instead of by the data.

</details>

<details>
<summary>Why does <code>full</code> use a much smaller learning rate than <code>frozen</code>?</summary>

Full training changes pretrained weights that already hold useful knowledge, and big steps would wreck it. The new head starts random, so it has nothing to lose.

</details>

---

[← Module 3: Inside the Transformer](03-inside-the-transformer.md) · [All modules](../README.md#modules) · [Module 5: Fine-tune efficiently →](05-fine-tune-efficiently.md)
