"""Turn results/*.json into results/summary.md and figures/*.png."""
import json, os
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
L = []
def acc(r, key="pred"):
    return float(np.mean(np.array(r["y"]) == np.array(r[key])))
def ms(v):
    v = np.array(v) * 100
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}"

# ---- within-person ----
W = json.load(open("results/within.json"))
L.append("## 1. Within-person decoding (5-fold CV, 10 people)\n")
L.append("Chance is 25% (four balanced classes). Mean ± SD across people.\n")
L.append("| Condition | Real EEG | Shuffled labels (control) | Noise input (control) | People above chance (p<0.05) |")
L.append("|---|---|---|---|---|")
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, cond in enumerate(("inner", "pronounced")):
    row = {}
    for ctl in ("real", "shuffled", "noise"):
        rs = sorted([r for r in W if r["cond"] == cond and r["control"] == ctl], key=lambda r: r["subject"])
        row[ctl] = [acc(r) for r in rs]
        if ctl == "real":
            sig = sum(binomtest(int(np.sum(np.array(r["y"]) == np.array(r["pred"]))), len(r["y"]), 0.25,
                                alternative="greater").pvalue < 0.05 for r in rs)
    L.append(f"| {cond} | {ms(row['real'])} | {ms(row['shuffled'])} | {ms(row['noise'])} | {sig} of 10 |")
    for j, ctl in enumerate(("real", "shuffled", "noise")):
        x = i * 4 + j
        ax.bar(x, np.mean(row[ctl]) * 100, color=["#1f3a5f", "#9aa5b1", "#d0d5db"][j],
               label=ctl if i == 0 else None)
        ax.scatter(np.full(10, x) + np.random.default_rng(0).uniform(-.2, .2, 10), np.array(row[ctl]) * 100,
                   s=8, color="k", zorder=3)
ax.axhline(25, ls="--", color="r", lw=1, label="chance")
ax.set_xticks([1, 5]); ax.set_xticklabels(["inner speech", "pronounced speech"])
ax.set_ylabel("accuracy (%)"); ax.legend(fontsize=8, frameon=False); ax.set_title("Within-person decoding vs controls")
fig.tight_layout(); fig.savefig("figures/within_controls.png", dpi=150)

# ---- quantisation ----
L.append("\n## 4. Int8 weight quantisation (within-person models)\n")
L.append("| Condition | fp32 accuracy | int8 accuracy | Weight storage fp32 → int8 |")
L.append("|---|---|---|---|")
for cond in ("inner", "pronounced"):
    rs = [r for r in W if r["cond"] == cond and r["control"] == "real"]
    L.append(f"| {cond} | {ms([acc(r) for r in rs])} | {ms([acc(r, 'pred_int8') for r in rs])} | "
             f"{rs[0]['bytes_fp32']/1024:.1f} KB → {rs[0]['bytes_int8']/1024:.1f} KB |")

# ---- sessions ----
S = json.load(open("results/session.json"))
L.append("\n## 2. Across sessions (train on two sessions, test on the held-out one)\n")
L.append("| Condition | Held-out session accuracy | Within-person CV accuracy (from table 1) |")
L.append("|---|---|---|")
for cond in ("inner", "pronounced"):
    per = [np.mean([acc(r) for r in S if r["cond"] == cond and r["subject"] == s]) for s in range(1, 11)]
    wi = [acc(r) for r in W if r["cond"] == cond and r["control"] == "real"]
    L.append(f"| {cond} | {ms(per)} | {ms(wi)} |")

# ---- LOSO ----
P = json.load(open("results/loso.json"))
L.append("\n## 3. New person: leave-one-person-out, then calibrate with k trials per class\n")
methods = ["zero_shot", "scratch", "head_only", "adapter", "full"]
names = {"zero_shot": "Shared model, no calibration", "scratch": "Train from scratch on k trials",
         "head_only": "Fine-tune classifier only", "adapter": "Low-rank channel adapter (r=4) + classifier",
         "full": "Fine-tune whole model"}
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, cond in zip(axs, ("inner", "pronounced")):
    L.append(f"\n**{cond} speech** (mean ± SD across 10 held-out people, 2 calibration draws each)\n")
    L.append("| Method | k=5 | k=10 | k=20 |"); L.append("|---|---|---|---|")
    for m in methods:
        cells, means = [], []
        for k in (5, 10, 20):
            per = [np.mean([r["acc"] for r in P if r["cond"] == cond and r["subject"] == s and r["k"] == k
                            and r["method"] == m]) for s in range(1, 11)]
            cells.append(ms(per)); means.append(np.mean(per) * 100)
        L.append(f"| {names[m]} | " + " | ".join(cells) + " |")
        ax.plot([5, 10, 20], means, marker="o", label=names[m])
    ax.axhline(25, ls="--", color="r", lw=1); ax.set_title(f"{cond} speech, new person"); ax.set_xlabel("calibration trials per class")
axs[0].set_ylabel("accuracy (%)"); axs[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("figures/new_person_calibration.png", dpi=150)

open("results/summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
