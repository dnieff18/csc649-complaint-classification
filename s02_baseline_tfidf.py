"""Step 2 - TF-IDF + Logistic Regression baseline (C chosen on validation macro F1)."""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import config as C
from common import basic_metrics

labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
lab2id = {l: i for i, l in enumerate(labels)}
tr, va, te = (pd.read_csv(os.path.join(C.DATA_DIR, f"{s}.csv")) for s in ("train", "val", "test"))
ytr, yva, yte = (d["label"].map(lab2id).values for d in (tr, va, te))

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000,
                      sublinear_tf=True, strip_accents="unicode")
t0 = time.perf_counter()
Xtr = vec.fit_transform(tr["text"])
Xva, Xte = vec.transform(va["text"]), vec.transform(te["text"])

best = None
search = []
for c in (0.5, 1.0, 2.0, 4.0, 8.0):
    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    f1 = basic_metrics(yva, clf.predict(Xva))["macro_f1"]
    search.append({"C": c, "val_macro_f1": f1})
    print(f"C={c}: val macro F1 = {f1:.4f}")
    if best is None or f1 > best[0]:
        best = (f1, c, clf)
train_time = time.perf_counter() - t0
clf = best[2]

t1 = time.perf_counter()
p_te = clf.predict_proba(Xte)
infer_ms = (time.perf_counter() - t1) / len(te) * 1000
p_va = clf.predict_proba(Xva)
np.save(os.path.join(C.OUT_DIR, "baseline_probs_val.npy"), p_va)
np.save(os.path.join(C.OUT_DIR, "baseline_probs_test.npy"), p_te)

m = basic_metrics(yte, p_te.argmax(1))
m["roc_auc_macro_ovr"] = roc_auc_score(yte, p_te, multi_class="ovr", average="macro")
m.update({"best_C": best[1], "train_time_s": train_time, "infer_ms_per_doc": infer_ms,
          "C_search": search})
json.dump(m, open(os.path.join(C.RES_DIR, "baseline_metrics.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in m.items() if k != "C_search"}, indent=2))
