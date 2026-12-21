"""MODULE 5 - LoRA from scratch (Low-Rank Adaptation, Hu et al. 2021).

A linear layer computes  W x.  Full fine-tuning changes every number in W.
LoRA freezes W and learns a small correction next to it:

    output = W x + (alpha / r) * B (A x)

If W is 768 x 768 it has 589,824 numbers. With r = 8, A is 8 x 768 and B is
768 x 8: together 12,288 numbers, about 2% as many.
"""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False  # the pretrained knowledge stays untouched
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        # A random, B zero -> B A = 0, so at step 0 the model behaves exactly
        # like the pretrained one. (If BOTH were zero, neither would get a
        # gradient and nothing could ever be learned.)
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scale * (self.dropout(x) @ self.A.T @ self.B.T)


def add_lora(model, targets=("query", "value", "q_lin", "v_lin"), **kwargs):
    """Swap the attention query/value layers for LoRA versions. Returns the count."""
    found = [(parent, name, child)
             for parent in model.modules()
             for name, child in parent.named_children()
             if name in targets and isinstance(child, nn.Linear)]
    for parent, name, child in found:
        setattr(parent, name, LoRALinear(child, **kwargs))
    if not found:
        raise ValueError(f"No layers named {targets}. Print the model to find its names.")
    return len(found)


if __name__ == "__main__":
    # Three facts to verify yourself. Run: python lora.py
    torch.manual_seed(0)
    base = nn.Linear(768, 768)
    x, target = torch.randn(4, 768), torch.randn(4, 768)
    before, w0 = base(x).detach(), base.weight.detach().clone()
    layer = LoRALinear(base, dropout=0.0)

    print("1. Unchanged at the start:", torch.allclose(layer(x), before))
    small = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    print(f"2. Trainable: {small:,} of {small + sum(p.numel() for p in base.parameters()):,}")
    opt = torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad], lr=1e-2)
    first = nn.functional.mse_loss(layer(x), target).item()
    for _ in range(100):
        opt.zero_grad()
        loss = nn.functional.mse_loss(layer(x), target)
        loss.backward()
        opt.step()
    print(f"3. It learns (loss {first:.2f} -> {loss.item():.2f}) while the original "
          f"weights stay identical: {torch.equal(base.weight, w0)}")
