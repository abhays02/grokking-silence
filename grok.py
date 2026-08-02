import numpy as np
import json

rng = np.random.default_rng(0)

# Task: learn (a + b) mod p from one-hot(a), one-hot(b) pairs.
# Architecture follows the minimal grokking setups in Power et al. 2022
# (arXiv:2201.02177) and Gromov 2023 (arXiv:2301.02679): a linear
# embedding, a quadratic nonlinearity, a linear readout. Trained with
# weight decay (AdamW) on a held-out fraction of the a,b pairs.

p = 47
k = 64          # embedding width
train_frac = 0.35
wd = 0.02        # weight decay coefficient
lr = 0.01
epochs = 20000

# --- data ---
pairs = [(a, b) for a in range(p) for b in range(p)]
rng.shuffle(pairs)
n_train = int(len(pairs) * train_frac)
train_pairs = pairs[:n_train]
test_pairs = pairs[n_train:]

def batch_arrays(pairs):
    A = np.array([a for a, b in pairs])
    B = np.array([b for a, b in pairs])
    C = np.array([(a + b) % p for a, b in pairs])
    return A, B, C

A_tr, B_tr, C_tr = batch_arrays(train_pairs)
A_te, B_te, C_te = batch_arrays(test_pairs)

# --- params ---
E = rng.normal(0, 1 / np.sqrt(p), size=(p, k))       # embedding table
W = rng.normal(0, 1 / np.sqrt(k), size=(k, p))        # readout
bO = np.zeros(p)

def forward(A, B, E, W, bO):
    ea = E[A]                      # (n,k)
    eb = E[B]
    h_pre = ea + eb                # (n,k)
    h = h_pre ** 2                 # quadratic nonlinearity
    logits = h @ W + bO            # (n,p)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return ea, eb, h_pre, h, probs

def loss_and_acc(A, B, C, E, W, bO):
    _, _, _, _, probs = forward(A, B, E, W, bO)
    n = len(C)
    ce = -np.log(probs[np.arange(n), C] + 1e-12).mean()
    acc = (probs.argmax(axis=1) == C).mean()
    return ce, acc

# AdamW state
mE, vE = np.zeros_like(E), np.zeros_like(E)
mW, vW = np.zeros_like(W), np.zeros_like(W)
mb, vb = np.zeros_like(bO), np.zeros_like(bO)
beta1, beta2, eps = 0.9, 0.999, 1e-8

log = []
n = len(train_pairs)
for t in range(1, epochs + 1):
    ea, eb, h_pre, h, probs = forward(A_tr, B_tr, E, W, bO)
    Y = np.zeros((n, p)); Y[np.arange(n), C_tr] = 1.0
    dlogits = (probs - Y) / n                       # (n,p)

    dW = h.T @ dlogits
    dbO = dlogits.sum(axis=0)
    dh = dlogits @ W.T                               # (n,k)
    dh_pre = dh * 2 * h_pre                           # d(h_pre^2)/dh_pre
    dE = np.zeros_like(E)
    np.add.at(dE, A_tr, dh_pre)
    np.add.at(dE, B_tr, dh_pre)

    # decoupled weight decay (AdamW, Loshchilov & Hutter 2019): decay is
    # applied directly to the parameter, not folded into the gradient
    # before Adam's per-parameter normalization -- folding it in (plain
    # "Adam + L2") makes the tiny early-training task-gradient get
    # swamped by the decay term once Adam rescales it, and every weight
    # decays straight to zero before the model ever gets a foothold.
    for (param, grad, m, v) in [(E, dE, mE, vE), (W, dW, mW, vW), (bO, dbO, mb, vb)]:
        m *= beta1; m += (1 - beta1) * grad
        v *= beta2; v += (1 - beta2) * (grad ** 2)
        mhat = m / (1 - beta1 ** t)
        vhat = v / (1 - beta2 ** t)
        param -= lr * mhat / (np.sqrt(vhat) + eps)
        param -= lr * wd * param

    if t % 20 == 0 or t == 1:
        tr_loss, tr_acc = loss_and_acc(A_tr, B_tr, C_tr, E, W, bO)
        te_loss, te_acc = loss_and_acc(A_te, B_te, C_te, E, W, bO)
        log.append(dict(epoch=t, train_loss=float(tr_loss), train_acc=float(tr_acc),
                         test_loss=float(te_loss), test_acc=float(te_acc)))
        if t % 500 == 0 or t == 1:
            print(f"epoch {t:5d}  train_acc {tr_acc:.3f}  test_acc {te_acc:.3f}  test_loss {te_loss:.3f}")

with open("grok_log.json", "w") as f:
    json.dump(dict(p=p, k=k, train_frac=train_frac, wd=wd, lr=lr, epochs=epochs, log=log), f)

# report key milestones
tr_100 = next((r["epoch"] for r in log if r["train_acc"] >= 0.999), None)
te_90 = next((r["epoch"] for r in log if r["test_acc"] >= 0.9), None)
print("train hits ~100% at epoch", tr_100)
print("test crosses 90% at epoch", te_90)
