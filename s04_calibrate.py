"""Step 4 - temperature scaling on VALIDATION logits only (Guo et al., 2017), for every trained
encoder, then choose the stage-1 encoder of the cascade.

The encoder with the higher validation macro F1 becomes stage 1 (ties -> the faster one, ModernBERT).
The test set is never used for this choice. Calibrated confidence is what the cascade threshold uses.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import config as C
from common import basic_metrics, ece, softmax

labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
lab2id = {l: i for i, l in enumerate(labels)}
y = {s: pd.read_csv(os.path.join(C.DATA_DIR, f"{s}.csv"))["label"].map(lab2id).values
     for s in ("val", "test")}

trained = [k for k in C.ENCODERS if os.path.exists(os.path.join(C.OUT_DIR, f"{k}_logits_val.npy"))]
if not trained:
    raise SystemExit("No encoder logits found - run s03_train_encoder.py first.")

calib, rows = {}, []
fig, ax = plt.subplots(figsize=(5.5, 5))
bins = np.linspace(0, 1, 11)


def reliability(p, yy):
    conf, corr = p.max(1), (p.argmax(1) == yy)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 10:
            xs.append(conf[m].mean())
            ys.append(corr[m].mean())
    return xs, ys


for k in trained:
    z = {s: np.load(os.path.join(C.OUT_DIR, f"{k}_logits_{s}.npy")) for s in ("val", "test")}

    def nll(logT):
        p = softmax(z["val"], np.exp(logT))
        return -np.mean(np.log(p[np.arange(len(p)), y["val"]] + 1e-12))

    T = float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))
    out = {"temperature": T}
    for s in ("val", "test"):
        p0, p1 = softmax(z[s]), softmax(z[s], T)
        out[f"{s}_ece_before"], out[f"{s}_ece_after"] = ece(p0, y[s]), ece(p1, y[s])
        np.save(os.path.join(C.OUT_DIR, f"{k}_probs_{s}.npy"), p1)
    calib[k] = out
    tr = {}
    tj = os.path.join(C.RES_DIR, f"{k}_train.json")
    if os.path.exists(tj):
        tr = json.load(open(tj))
    vm = basic_metrics(y["val"], z["val"].argmax(1))
    rows.append({"encoder": C.ENCODERS[k]["name"], "key": k, "val_macro_f1": vm["macro_f1"],
                 "val_accuracy": vm["accuracy"], "temperature": T,
                 "val_ece_before": out["val_ece_before"], "val_ece_after": out["val_ece_after"],
                 "params_millions": (tr.get("n_params") or 0) / 1e6,
                 "train_time_min": (tr.get("train_time_s") or 0) / 60,
                 "infer_ms_per_doc": tr.get("test_infer_ms_per_doc")})
    for name, p, ls in (("before", softmax(z["test"]), "--"), ("after", softmax(z["test"], T), "-")):
        xs, ys = reliability(p, y["test"])
        ax.plot(xs, ys, ls, marker="o", label=f"{C.ENCODERS[k]['name']} {name} scaling")

ax.plot([0, 1], [0, 1], ":", color="grey", label="perfect calibration")
ax.set_xlabel("Mean predicted confidence")
ax.set_ylabel("Observed accuracy")
ax.set_title("Reliability diagram (test set)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(C.FIG_DIR, "fig_reliability.png"), dpi=200)

tbl = pd.DataFrame(rows)
tbl.to_csv(os.path.join(C.RES_DIR, "table_encoder_comparison_val.csv"), index=False)
order = {k: i for i, k in enumerate(C.ENCODERS)}       # ModernBERT is listed first = tie winner
best = sorted(rows, key=lambda r: (-round(r["val_macro_f1"], 4), order[r["key"]]))[0]["key"]
choice = {"stage1": best, "reason": "higher validation macro F1", "compared": trained}
json.dump(choice, open(os.path.join(C.RES_DIR, "encoder_choice.json"), "w"), indent=2)
# calibration.json keeps the stage-1 temperature (used by the web app); all encoders are listed too
json.dump({**calib[best], "encoder": best, "all": calib},
          open(os.path.join(C.RES_DIR, "calibration.json"), "w"), indent=2)
print(tbl.round(4).to_string(index=False))
print("Stage 1 encoder:", best)
if len(trained) < len(C.ENCODERS):
    print("Note: not every encoder is trained yet:", [k for k in C.ENCODERS if k not in trained])
