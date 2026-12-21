"""MODULE 1 demo - What the model sees instead of words. Run: python demos/tokens.py"""
import argparse

from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", default="distilbert/distilroberta-base")
p.add_argument("--text", help="try your own sentence")
args = p.parse_args()
tokenizer = AutoTokenizer.from_pretrained(args.model)

examples = [args.text] if args.text else [
    "How do I bake bread?", "HOW DO I BAKE BREAD?", "How do I b4k3 br34d?",
    "How do I baek braed?", "antidisestablishmentarianism"]
print(f"This tokenizer knows {len(tokenizer):,} different tokens.\n")
for text in examples:
    ids = tokenizer(text)["input_ids"]
    print(text)
    print("  pieces:", [tokenizer.decode([i]) for i in ids])
    print("  ids:   ", ids, f"({len(ids)} tokens)\n")
