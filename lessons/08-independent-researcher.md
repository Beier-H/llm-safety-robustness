# Module 8: Become an independent researcher

***How do we turn experiments into defensible conclusions?***

Ablation studies · reproducibility · research reports

> [!TIP]
> **Predict first.** Train the same model twice with different seeds. How far apart will the scores be?

## The idea

"My model scored 0.91" is an observation. "LoRA matches full fine-tuning on this task" is a **claim**, and claims need evidence.

**Ablation study:** change *one* thing, keep everything else fixed. If two things changed, you cannot say which one mattered.

**Reproducibility:** someone else gets the same result from your code. This repo pins the dataset version, sets seeds and saves every run's settings.

**Noise:** the random seed alone moves results. If seeds differ by 0.01, a 0.01 "improvement" is not evidence.

```mermaid
flowchart LR
  A["Question"] --> B["Prediction"]
  B --> C["Change<br/>one thing"]
  C --> D["Several<br/>seeds"]
  D --> E["Compare on<br/>validation"]
  E --> F["Report<br/>test once"]
```

## Run it

Measure your noise first:

```bash
python 04_train.py --mode lora --seed 1 --name lora_s1
```
```bash
python 04_train.py --mode lora --seed 2 --name lora_s2
```

Then change one thing, for example the amount of data:

```bash
python 04_train.py --mode lora --limit 2000 --name lora_2k
```
```bash
python 04_train.py --mode lora --limit 8000 --name lora_8k
```

Collect everything in one table:

```bash
python compare_runs.py
```

## Read the code

- [`compare_runs.py`](../compare_runs.py): groups runs that differ only in seed and shows mean ± spread.

## Write your report

Copy this into a new file called `REPORT.md`:

```markdown
# Title: the question, not the method
**Claim.** One sentence, with a number and its range.
**Setup.** Data version, cleaning, models, settings, seeds.
**Results.** One table and one chart. Test numbers appear once.
**Ablation.** What changed, what stayed fixed, what it showed.
**Where it fails.** Categories, robustness, fairness.
**Limits.** What this does NOT show.
**Reproduce.** The exact commands.
```

## Your own research

1. **Train for robustness.** Add typos to some training prompts. What does it cost on clean text?
2. **Compare encoders.** Pass another model to `--model`. If LoRA finds no layers, print the model and add their names.
3. **Judge responses.** Aegis labels those too. Careful: some of those labels were made by other models, not people.
4. **Predict the category**, not only safe or unsafe.
5. **Use LoRA on the chat model** from Module 3.

## Check yourself

Answer first, then open.

<details>
<summary>You tried 30 settings and report the best validation score. What is wrong?</summary>

With 30 tries, one will look good by luck. Say how many you tried, and confirm the winner on test once.

</details>

<details>
<summary>LoRA scores 0.90 ± 0.01 and full 0.91 ± 0.01. Which is better?</summary>

You cannot tell. An honest conclusion: “we found no clear difference, and LoRA trained 0.9% of the weights.” That is a useful result.

</details>

<details>
<summary>Is a negative result worth publishing?</summary>

Yes, if the experiment was fair. It saves others the same work.

</details>

---

[← Module 7: Discover where models fail](07-where-models-fail.md) · [All modules](../README.md#modules)
