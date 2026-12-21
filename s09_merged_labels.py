"""Step 9 (E12) - merged-label analysis. No training and no API calls (takes a few seconds).

The 8 issue labels are grouped into 5 broader groups: the three credit-report issues become one
group and the two debt-collection issues another. The saved test predictions are scored again.
If accuracy jumps after merging, most mistakes are between issues whose meaning overlaps,
not misunderstandings of the complaint.
Needs results/test_predictions.csv (from s06). The TF-IDF row is added if outputs/baseline_probs_test.npy exists.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import config as C

GROUPS = {
    "Incorrect information on your report": "Credit report problem",
    "Improper use of your report": "Credit report problem",
    "Problem with a company's investigation into an existing problem": "Credit report problem",
    "Attempts to collect debt not owed": "Debt collection problem",
    "Written notification about debt": "Debt collection problem",
}
g = lambda s: s.map(lambda x: GROUPS.get(x, x))

labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
pred = pd.read_csv(os.path.join(C.RES_DIR, "test_predictions.csv"))
models = [("Encoder (stage 1)", "bert_label"), ("Cascade (chosen τ)", "final_label")]
base_path = os.path.join(C.OUT_DIR, "baseline_probs_test.npy")
if os.path.exists(base_path):
    pred["baseline_label"] = [labels[k] for k in np.load(base_path).argmax(1)]
    models.insert(0, ("TF-IDF + LogReg", "baseline_label"))

y8, y5 = pred["true_label"], g(pred["true_label"])
rows = []
for name, col in models:
    p8, p5 = pred[col], g(pred[col])
    wrong = p8 != y8
    rows.append({"model": name,
                 "accuracy_8_issues": accuracy_score(y8, p8), "macro_f1_8_issues": f1_score(y8, p8, average="macro"),
                 "accuracy_5_groups": accuracy_score(y5, p5), "macro_f1_5_groups": f1_score(y5, p5, average="macro"),
                 "errors_within_same_group": float((wrong & (p5 == y5)).sum() / max(1, wrong.sum()))})
tbl = pd.DataFrame(rows)
tbl.to_csv(os.path.join(C.RES_DIR, "table_merged_labels.csv"), index=False)

grp = sorted(y5.unique())
per = pd.DataFrame({"group": grp, "test_support": [int((y5 == x).sum()) for x in grp]})
for name, col in models:
    per[f"f1_{col}"] = f1_score(y5, g(pred[col]), average=None, labels=grp)
per.to_csv(os.path.join(C.RES_DIR, "table_merged_labels_per_group.csv"), index=False)

summary_path = os.path.join(C.RES_DIR, "summary.json")
if os.path.exists(summary_path):
    s = json.load(open(summary_path))
    s["merged_labels"] = {"groups": GROUPS, "results": rows}
    json.dump(s, open(summary_path, "w"), indent=2, default=float)

pd.set_option("display.width", 200)
print(tbl.round(3).to_string(index=False))
print()
print(per.round(3).to_string(index=False))
