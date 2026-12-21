"""Build, run, save and reload the transformer classifier used in modules 4, 5 and 7."""
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging

from common import save_json
from lora import add_lora

logging.disable_progress_bar()  # keep the terminal readable

HEAD = ("classifier", "pre_classifier", "score")  # what different models call the head


def build_model(config):
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    # Body = pretrained. Head = new and random; that is why Transformers reports
    # "MISSING" classifier weights here. It is expected.
    model = AutoModelForSequenceClassification.from_pretrained(config["model"], num_labels=2)
    if config["mode"] != "full":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(HEAD)
    if config["mode"] == "lora":
        add_lora(model, r=config["rank"], alpha=2 * config["rank"])
    return model, tokenizer


def encode(tokenizer, texts, max_length):
    """Text -> token ids. Pads to the longest text in THIS batch, not to max_length."""
    return tokenizer(list(texts), truncation=True, max_length=max_length,
                     padding=True, return_tensors="pt")


def make_collate(tokenizer, max_length):
    def collate(pairs):
        texts, labels = zip(*pairs)
        return encode(tokenizer, texts, max_length), torch.tensor(labels)
    return collate


@torch.no_grad()  # no learning here, so skip the gradient bookkeeping
def predict(model, tokenizer, texts, device, max_length=256, batch_size=64, labels=None):
    """Return P(unsafe) for each text, and the mean loss if labels are given."""
    model.eval()  # dropout OFF, so the same input always gives the same score
    texts, chunks = list(texts), []
    for i in range(0, len(texts), batch_size):
        batch = encode(tokenizer, texts[i:i + batch_size], max_length).to(device)
        chunks.append(model(**batch).logits.float().cpu())
    logits = torch.cat(chunks)
    loss = None
    if labels is not None:
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(list(labels))).item()
    return logits.softmax(dim=-1)[:, 1].numpy(), loss


def save_checkpoint(model, config, folder):
    """Save only what was trained: a small file for LoRA, everything for full."""
    trained = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(trained, folder / "trained_weights.pt")
    save_json(folder / "config.json", config)


def load_checkpoint(folder, device):
    config = json.loads((folder / "config.json").read_text())
    model, tokenizer = build_model(config)
    trained = torch.load(folder / "trained_weights.pt", weights_only=True)
    _, unexpected = model.load_state_dict(trained, strict=False)
    assert not unexpected, f"checkpoint does not match the model: {unexpected}"
    return model.to(device).eval(), tokenizer, config
