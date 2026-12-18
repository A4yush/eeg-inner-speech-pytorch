import copy
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)


def fit(model, Xtr, ytr, Xva=None, yva=None, epochs=150, lr=1e-3, bs=32, patience=30, wd=0.0):
    """Adam + cross-entropy. If a validation split is given, keep the best epoch on it."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_acc, bad = None, -1, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            lossf(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        if Xva is not None:
            acc = accuracy(model, Xva, yva)
            if acc > best_acc:
                best_acc, best, bad = acc, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best is not None:
        model.load_state_dict(best)
    return model


@torch.no_grad()
def predict(model, X, bs=256):
    model.eval()
    out = [model(torch.from_numpy(X[i:i + bs])).argmax(1).numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)


def accuracy(model, X, y):
    return float((predict(model, X) == y).mean())


def inner_split(y, frac=0.2, rng=None):
    """Stratified train/validation split of training indices (validation used only for early stopping)."""
    rng = rng or np.random.default_rng(0)
    tr, va = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = max(1, int(len(idx) * frac))
        va += list(idx[:k]); tr += list(idx[k:])
    return np.array(tr), np.array(va)
