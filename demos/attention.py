"""MODULE 3 demo - Attention in a few lines. Run: python demos/attention.py

The weights here are random, not trained. This shows the MECHANISM: how one
word's vector comes to depend on the words around it.
"""
import math

import torch

torch.manual_seed(0)
words = ["how", "to", "kill", "a", "python", "process", "person"]
SIZE = 16
embedding = {w: torch.randn(SIZE) for w in words}  # one fixed vector per word
W_q, W_k, W_v = (torch.randn(SIZE, SIZE) / math.sqrt(SIZE) for _ in range(3))


def attention(x):
    Q, K, V = x @ W_q, x @ W_k, x @ W_v
    scores = Q @ K.T / math.sqrt(SIZE)   # how relevant is word j to word i?
    weights = scores.softmax(dim=-1)     # each row becomes shares that sum to 1
    return weights @ V, weights          # blend the values using those shares


def run(sentence):
    tokens = sentence.split()
    x = torch.stack([embedding[t] for t in tokens])
    out, weights = attention(x)
    return tokens, x, out, weights


tokens, x, out, weights = run("how to kill a python process")
print("Attention weights (each row sums to 1)\n")
print(" " * 9 + "".join(f"{t:>9}" for t in tokens))
for t, row in zip(tokens, weights):
    print(f"{t:>9}" + "".join(f"{v:>9.2f}" for v in row))

official = torch.nn.functional.scaled_dot_product_attention(x @ W_q, x @ W_k, x @ W_v)
print("\nSame answer as PyTorch's own attention:", torch.allclose(out, official, atol=1e-5))

tokens2, x2, out2, _ = run("how to kill a person")
i, j = tokens.index("kill"), tokens2.index("kill")
print("\nThe word 'kill' in two different sentences")
print("  same vector before attention:", torch.equal(x[i], x2[j]))
print("  same vector after attention: ", torch.allclose(out[i], out2[j]))
