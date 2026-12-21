"""MODULES 4 and 5 - Train a transformer classifier, with the training loop in the open.

--mode frozen : pretrained body fixed, only a new classification head learns
--mode lora   : body fixed, small LoRA adapters + head learn
--mode full   : every weight learns
"""
import argparse
import time

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from common import (BLUE, load_split, pick_device, ranking_metrics, report, run_dir,
                    save_json, set_seed, style)
from classifier import (build_model, load_checkpoint, make_collate, predict,
                        save_checkpoint)

LEARNING_RATE = {"frozen": 1e-3, "lora": 5e-4, "full": 2e-5}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=LEARNING_RATE, default="lora")
    p.add_argument("--model", default="distilbert/distilroberta-base")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, help="default depends on --mode")
    p.add_argument("--rank", type=int, default=8, help="LoRA rank r")
    p.add_argument("--max-length", type=int, default=256, help="tokens kept per prompt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="use only N training prompts")
    p.add_argument("--name", help="run name, default = mode")
    p.add_argument("--toy", action="store_true")
    args = p.parse_args()
    name, lr = args.name or args.mode, args.lr or LEARNING_RATE[args.mode]

    set_seed(args.seed)
    device = pick_device()
    train, val = load_split("train", args.toy), load_split("validation", args.toy)
    if args.limit:
        train = train.sample(min(args.limit, len(train)), random_state=args.seed)

    config = {"model": args.model, "mode": args.mode, "rank": args.rank,
              "max_length": args.max_length}
    model, tokenizer = build_model(config)
    model.to(device)
    trainable = [q for q in model.parameters() if q.requires_grad]
    n_train, n_all = sum(q.numel() for q in trainable), sum(q.numel() for q in model.parameters())
    print(f"mode={args.mode} device={device} lr={lr} prompts={len(train)}")
    print(f"trainable parameters: {n_train:,} of {n_all:,} ({n_train / n_all:.2%})")

    loader = DataLoader(list(zip(train.text, train.label)), batch_size=args.batch_size,
                        shuffle=True, collate_fn=make_collate(tokenizer, args.max_length))
    total = len(loader) * args.epochs
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    # Learning rate climbs for the first 10% of steps, then falls to zero.
    scheduler = get_linear_schedule_with_warmup(optimizer, total // 10, total)

    folder = run_dir(name, args.toy)
    losses, history, best, step, start = [], [], -1.0, 0, time.time()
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
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                left = (time.time() - start) / step * (total - step) / 60
                print(f"  step {step}/{total} loss {sum(losses[-50:]) / 50:.3f} "
                      f"(~{left:.0f} min left)", flush=True)

        # Validation tells us when to stop. The test set is not touched here.
        train_loss = sum(losses[-len(loader):]) / len(loader)
        val_scores, val_loss = predict(model, tokenizer, val.text, device,
                                       args.max_length, labels=val.label)
        auprc = ranking_metrics(val.label, val_scores)["auprc"]
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_auprc": auprc})
        print(f"epoch {epoch}: train loss {train_loss:.3f} | val loss {val_loss:.3f} "
              f"| val AUPRC {auprc:.3f}")
        if auprc > best:
            best = auprc
            save_checkpoint(model, config, folder)
            print("  best so far, checkpoint saved")

    save_json(folder / "history.json", {"args": vars(args), "lr": lr, "trainable": n_train,
                                        "total": n_all, "epochs": history})
    window = max(1, len(losses) // 50)
    smooth = [sum(losses[max(0, i - window):i + 1]) / len(losses[max(0, i - window):i + 1])
              for i in range(len(losses))]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(smooth, color=BLUE, linewidth=2)
    ax.set_ylim(bottom=0)
    style(ax, f"Training loss, {name} (smoothed)", "step", "cross-entropy loss")
    fig.tight_layout()
    fig.savefig(folder / "loss.png", dpi=150)

    # Reload the best checkpoint, then score validation and test once.
    model, tokenizer, config = load_checkpoint(folder, device)
    for split in ("validation", "test"):
        df = load_split(split, args.toy)
        scores, _ = predict(model, tokenizer, df.text, device, args.max_length)
        report(name, split, df, scores, args.toy)


if __name__ == "__main__":
    main()
