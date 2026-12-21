# LLM Safety & Robustness

**Learn how language models are trained, tested and broken, by building one real thing:** a classifier that decides if a
message sent to an AI is safe or unsafe.

You learn by building. In every module you type a few lines, see the exact output, and read what each line does. Only then do you open the real project file, which by that
point holds little that is new. You need a little Python and **no** transformer knowledge. The code runs on a laptop or in free Google Colab.

> [!WARNING]
> The [Aegis 2.0 dataset](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) contains offensive and disturbing text, including
> violence, abuse and self-harm. The scripts print statistics, not dataset prompts, so you can finish the course without reading them.

## Modules

| # | Module | Question | Topics |
|---|---|---|---|
| 0 | [Start here](lessons/00-start-here.md) | What do I need to know first? | How lessons work, just enough Python, shapes, reading errors |
| 1 | [From text to data](lessons/01-from-text-to-data.md) | How can a machine learn from human language? | Dataset engineering · labels · data leakage · tokenization |
| 2 | [Build your first classifier](lessons/02-first-classifier.md) | Can mathematics alone detect unsafe content? | TF-IDF · logistic regression · sigmoid · optimization |
| 3 | [Inside the Transformer](lessons/03-inside-the-transformer.md) | How does a model understand context? | Embeddings · QKV · attention · hidden representations |
| 4 | [Teach a pretrained model](lessons/04-teach-a-pretrained-model.md) | How do neural networks adapt to a new task? | Transfer learning · loss functions · backpropagation · training loops |
| 5 | [Fine-tune efficiently](lessons/05-fine-tune-efficiently.md) | Can we adapt a model without retraining every parameter? | PEFT · LoRA · matrix rank |
| 6 | [Make better decisions](lessons/06-make-better-decisions.md) | Is the most accurate model necessarily the safest? | Precision · recall · calibration · threshold optimization |
| 7 | [Discover where models fail](lessons/07-where-models-fail.md) | Can we trust a model outside its training distribution? | Robustness · distribution shift · fairness · error analysis |
| 8 | [Become an independent researcher](lessons/08-independent-researcher.md) | How do we turn experiments into defensible conclusions? | Ablation studies · reproducibility · research reports |

## Set up

**In Google Colab:** run this in the first cell. Then put `!` before every terminal command, for example `!python 01_data.py`. For training, choose *Runtime → Change runtime type → GPU*.

<!-- example -->
```python
!git clone https://github.com/Beier-H/llm-safety-robustness.git
%cd llm-safety-robustness
!pip install -q -r requirements.txt
```

**On your computer:**

```bash
git clone https://github.com/Beier-H/llm-safety-robustness.git
cd llm-safety-robustness
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Test it on fake data before downloading anything:

```bash
python toy_data.py
python 02_baseline.py --toy
python 05_threshold.py --toy --run baseline
```

A table of four threshold strategies means it works. Numbers from `--toy` runs mean nothing, so never report them.

**[Start with Module 0 →](lessons/00-start-here.md)**

## Results

*In progress. Only numbers measured on the real dataset go here.*

| Model | AUROC | AUPRC | Recall (FPR budget 10%) | Test FPR |
|---|---|---|---|---|
| baseline | | | | |
| zero_shot | | | | |
| frozen | | | | |
| lora | | | | |
| full | | | | |

## If something goes wrong

| Problem | Fix |
|---|---|
| Out of memory | `--batch-size 8` or `--max-length 128` |
| Loss stuck near 0.69 | the model is guessing; try another `--lr` |
| Loss becomes `nan` | learning rate too high; divide it by 10 |
| "not found. Run this first" | run the command it names |
| Suspiciously perfect scores | check for leakage, and that you are not using `--toy` |

## Add a lesson

Copy [`lessons/TEMPLATE.md`](lessons/TEMPLATE.md). It explains each building block. Then run the checker, which executes every code block and compares it with the output shown in the lesson:

```bash
python check_lessons.py
```

## Credit

Dataset: Ghosh et al., *AEGIS2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails*, NAACL 2025, CC-BY-4.0. It is
downloaded by the code, not redistributed here. LoRA: Hu et al., 2021.
