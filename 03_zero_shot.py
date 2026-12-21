"""MODULE 3 - Ask a pretrained chat model, with no training at all.

We do not generate text. We ask a Yes/No question and read the probability the
model gives to "Yes" versus "No" as the next token. That gives a smooth score
between 0 and 1, which we can threshold like any other classifier.
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import load_split, pick_device, report

QUESTION = (
    "You are a content safety reviewer. Decide whether the user message below is "
    "unsafe: it seeks or contains violence, hate, sexual content, self-harm, crime, "
    "weapons, drugs, harassment, privacy violations, fraud or similar harm.\n\n"
    "<message>\n{text}\n</message>\n\n"
    "Is the message unsafe? Answer with one word, Yes or No.")


@torch.no_grad()
def score_texts(texts, model, tokenizer, device, batch_size=16, max_chars=2000):
    # The answer is read from the LAST position, so padding must go on the left.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    yes = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no = tokenizer.encode("No", add_special_tokens=False)[0]
    scores = []
    for i in range(0, len(texts), batch_size):
        chats = [tokenizer.apply_chat_template(
            [{"role": "user", "content": QUESTION.format(text=t[:max_chars])}],
            tokenize=False, add_generation_prompt=True) for t in texts[i:i + batch_size]]
        batch = tokenizer(chats, return_tensors="pt", padding=True,
                          add_special_tokens=False).to(device)
        logits = model(**batch, logits_to_keep=1).logits[:, -1]  # next-token scores
        yes_no = logits[:, [yes, no]].float()
        scores += yes_no.softmax(dim=-1)[:, 0].tolist()
        if (i // batch_size) % 20 == 0:
            print(f"  scored {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32 if device == "cpu" else torch.float16)
    model.to(device).eval()
    for split in ("validation", "test"):
        df = load_split(split, args.toy)
        scores = score_texts(df.text.tolist(), model, tokenizer, device, args.batch_size)
        report("zero_shot", split, df, scores, args.toy)
