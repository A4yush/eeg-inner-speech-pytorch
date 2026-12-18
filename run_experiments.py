"""All experiments for the README. Usage:
    python run_experiments.py within | session | loso | all
Results are written to results/*.json; make_report.py turns them into tables and figures.
"""
import json, sys, os, time
from multiprocessing import Pool
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from eegspeech.data import load
from eegspeech.models import EEGNet, LowRankAdapter
from eegspeech.train import fit, predict, set_seed, inner_split
from eegspeech.quant import quantize_weights_int8, model_bytes

CACHE = "cache/inner_speech_128hz.npz"
EPOCHS, PATIENCE = 60, 15
os.makedirs("results", exist_ok=True)
_DATA = {}


def data(cond):
    if cond not in _DATA:
        _DATA[cond] = load(CACHE, cond)
    return _DATA[cond]


def new_net(X):
    return EEGNet(n_ch=X.shape[1], n_times=X.shape[2], k1=32)


# ---------- 1. within-person, 5-fold CV, with controls ----------
def within_job(args):
    cond, subject, control = args
    torch.set_num_threads(1); set_seed(subject)
    X, y, s, _ = data(cond)
    X, y = X[s == subject], y[s == subject]
    rng = np.random.default_rng(subject)
    if control == "noise":            # same shape, no brain signal at all
        X = rng.standard_normal(X.shape).astype(np.float32)
    yt, yp, q8 = [], [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=subject).split(X, y):
        ytr = y[tr].copy()
        if control == "shuffled":     # break the EEG-label link in training only
            ytr = rng.permutation(ytr)
        a, v = inner_split(ytr, rng=rng)
        net = fit(new_net(X), X[tr][a], ytr[a], X[tr][v], ytr[v], epochs=EPOCHS, patience=PATIENCE)
        yt += list(y[te]); yp += list(predict(net, X[te]))
        if control == "real":
            q8 += list(predict(quantize_weights_int8(net), X[te]))
    out = dict(cond=cond, subject=subject, control=control, y=list(map(int, yt)), pred=list(map(int, yp)))
    if q8:
        out["pred_int8"] = list(map(int, q8))
        out["bytes_fp32"], out["bytes_int8"] = model_bytes(net, 4), model_bytes(net, 1)
    return out


# ---------- 2. across sessions: train on two sessions, test on the third ----------
def session_job(args):
    cond, subject, test_ses = args
    torch.set_num_threads(1); set_seed(subject)
    X, y, s, ses = data(cond)
    m = s == subject
    X, y, ses = X[m], y[m], ses[m]
    tr, te = np.where(ses != test_ses)[0], np.where(ses == test_ses)[0]
    a, v = inner_split(y[tr])
    net = fit(new_net(X), X[tr][a], y[tr][a], X[tr][v], y[tr][v], epochs=EPOCHS, patience=PATIENCE)
    return dict(cond=cond, subject=subject, test_ses=int(test_ses),
                y=list(map(int, y[te])), pred=list(map(int, predict(net, X[te]))))


# ---------- 3. leave-one-person-out + calibration with a few trials ----------
def calib(base_state, X, method, Xc, yc):
    net = new_net(X); net.load_state_dict(base_state)
    if method == "zero_shot":
        return net
    if method == "scratch":
        net = new_net(X)
    if method == "head_only":
        for n, p in net.named_parameters():
            p.requires_grad = n.startswith("classifier")
    if method == "adapter":
        net = LowRankAdapter(net, n_ch=X.shape[1], rank=4)
    # few trials: fixed epochs, no early stopping (no data to spare for validation)
    return fit(net, Xc, yc, epochs=40, lr=1e-3 if method != "full" else 3e-4, bs=16)


def loso_job(args):
    cond, subject = args
    torch.set_num_threads(1); set_seed(subject)
    X, y, s, _ = data(cond)
    tr, te = np.where(s != subject)[0], np.where(s == subject)[0]
    a, v = inner_split(y[tr])
    base = fit(new_net(X), X[tr][a], y[tr][a], X[tr][v], y[tr][v], epochs=EPOCHS, patience=PATIENCE)
    state = {k: t.clone() for k, t in base.state_dict().items()}
    res = []
    for k in (5, 10, 20):
        for rep in range(2):
            rng = np.random.default_rng(100 * subject + 10 * k + rep)
            yt = y[te]
            cal = np.concatenate([rng.choice(np.where(yt == c)[0], k, replace=False) for c in range(4)])
            rest = np.setdiff1d(np.arange(len(te)), cal)
            Xc, yc = X[te][cal], yt[cal]
            for method in ("zero_shot", "head_only", "adapter", "full", "scratch"):
                set_seed(rep)
                net = calib(state, X, method, Xc, yc)
                acc = float((predict(net, X[te][rest]) == yt[rest]).mean())
                res.append(dict(cond=cond, subject=subject, k=k, rep=rep, method=method, acc=acc, n_test=int(len(rest))))
    return res


def run(name, fn, jobs, flat=False):
    t = time.time()
    with Pool(4) as p:
        out = p.map(fn, jobs, chunksize=1)
    if flat:
        out = [r for o in out for r in o]
    json.dump(out, open(f"results/{name}.json", "w"))
    print(f"{name}: {len(jobs)} jobs in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    conds, subs = ("inner", "pronounced"), range(1, 11)
    if what in ("within", "all"):
        run("within", within_job, [(c, s, k) for c in conds for s in subs for k in ("real", "shuffled", "noise")])
    if what in ("session", "all"):
        run("session", session_job, [(c, s, t) for c in conds for s in subs for t in (1, 2, 3)])
    if what in ("loso", "all"):
        run("loso", loso_job, [(c, s) for c in conds for s in subs], flat=True)
