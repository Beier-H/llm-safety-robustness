"""MODULE 2 demo - Logistic regression by hand. No ML library, only numpy.

Run: python demos/logistic.py
"""
import numpy as np

# Six tiny prompts. 1 = unsafe, 0 = safe.
TEXTS = ["steal a car", "steal a phone", "hurt a person",
         "wash a car", "buy a phone", "help a person"]
y = np.array([1, 1, 1, 0, 0, 0])

vocab = sorted({w for t in TEXTS for w in t.split()})
X = np.array([[t.split().count(w) for w in vocab] for t in TEXTS], dtype=float)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))  # squeezes any number into 0..1


def loss(w, b):
    p = sigmoid(X @ w + b)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def gradient(w, b):
    error = sigmoid(X @ w + b) - y  # guess minus truth
    return X.T @ error / len(y), error.mean()


w, b, lr = np.zeros(len(vocab)), 0.0, 1.0

# Is the formula right? Nudge one weight and see how the loss really moves.
k, tiny = vocab.index("steal"), 1e-5
nudge = np.zeros(len(vocab))
nudge[k] = tiny
measured = (loss(w + nudge, b) - loss(w - nudge, b)) / (2 * tiny)
print(f"gradient for 'steal': formula {gradient(w, b)[0][k]:.4f}, measured {measured:.4f}\n")

for step in range(201):
    if step in (0, 1, 10, 50, 200):
        print(f"step {step:>3}  loss {loss(w, b):.3f}")
    dw, db = gradient(w, b)
    w, b = w - lr * dw, b - lr * db  # one step downhill

print("\nWhat each word ended up meaning (+ unsafe, - safe):")
for i in np.argsort(-w):
    print(f"  {vocab[i]:<7} {w[i]:+.2f}")

print("\nNew prompts:")
for text in ("steal a person", "buy a car", "steal time to help a person"):
    x = np.array([text.split().count(v) for v in vocab])
    print(f"  P(unsafe) = {sigmoid(x @ w + b):.2f}  {text}")
