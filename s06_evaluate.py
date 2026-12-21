"""Step 6 - all evaluation tables and figures for the report (no API calls).

E1  baseline vs encoders             E2  ModernBERT vs DeBERTa-v3 (stage-1 choice)
E3  calibration (ECE)                E4  threshold sweep on VALIDATION -> tau*
E5  ablation: top-3 vs all labels    E6  cascade vs LLM-only (Gemini, open LLM)
E7  efficiency (tokens, latency)     E8  batched vs one-per-call Gemini answers
E9  ablation: with vs without calibration
E10 stage 3: human-review rule (review rate vs errors caught)
E11 Gemini vs open LLM as stage 2 at the same tau*
Run it again after s05b to add E6/E11 open-LLM rows.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, roc_auc_score

import config as C
from common import basic_metrics, cascade, ece, load_cache, probs_path, softmax, stage1_key, team_for, with_human

labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
lab2id = {l: i for i, l in enumerate(labels)}
short = [l if len(l) <= 38 else l[:36] + "…" for l in labels]
D = {s: pd.read_csv(os.path.join(C.DATA_DIR, f"{s}.csv"), dtype={"complaint_id": str}) for s in ("val", "test")}
y = {s: D[s]["label"].map(lab2id).values for s in ("val", "test")}
row_of = {s: {c: i for i, c in enumerate(D[s]["complaint_id"])} for s in ("val", "test")}
KEY = stage1_key()
ENC_NAME = C.ENCODERS[KEY]["name"]
trained = [k for k in C.ENCODERS if os.path.exists(probs_path(k, "val"))]
P = {s: np.load(probs_path(KEY, s)) for s in ("val", "test")}
PRAW = {s: softmax(np.load(probs_path(KEY, s, calibrated=False))) for s in ("val", "test")}
B = {s: np.load(os.path.join(C.OUT_DIR, f"baseline_probs_{s}.npy")) for s in ("val", "test")}
cache = load_cache(os.path.join(C.CACHE_DIR, C.LLM_CACHE_FILE))
single = load_cache(os.path.join(C.CACHE_DIR, C.LLM_SINGLE_CACHE_FILE))
open_cache = load_cache(os.path.join(C.CACHE_DIR, C.OPEN_LLM_CACHE_FILE))
R = lambda name: os.path.join(C.RES_DIR, name)
FIG = lambda name: os.path.join(C.FIG_DIR, name)
summary = {"labels": labels, "gemini_model": C.GEMINI_MODEL, "stage1": KEY, "stage1_name": ENC_NAME}


def answers(store, split, mode):
    """{row index: answer} for one split and mode (cache records are keyed by Complaint ID)."""
    return {row_of[split][c]: r["answer"] for (s, m, c), r in store.items()
            if s == split and m == mode and c in row_of[split]}


A = {s: answers(cache, s, "top3") for s in ("val", "test")}

# ------------------------------------------------ E4. threshold sweep on validation
rows = []
for tau in C.TAU_GRID:
    pred, st = cascade(P["val"], y["val"], A["val"], tau, labels)
    rows.append({**st, **basic_metrics(y["val"], pred)})
sweep = pd.DataFrame(rows)
sweep.to_csv(R("table_threshold_sweep_val.csv"), index=False)
assert sweep["missing_cache"].max() == 0, "Some deferred val items have no LLM answer - finish s05 first."
best = sweep.sort_values(["macro_f1", "deferral_rate"], ascending=[False, True]).iloc[0]
tau_star = float(best["tau"])
summary["tau_star"] = tau_star
enc_val_f1 = basic_metrics(y["val"], P["val"].argmax(1))["macro_f1"]

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(sweep["tau"], sweep["macro_f1"], marker="o", label="Cascade macro F1")
ax1.axhline(enc_val_f1, ls="--", color="grey", label=f"{ENC_NAME} alone")
ax1.axvline(tau_star, ls=":", color="black")
ax1.set_xlabel("Confidence threshold τ")
ax1.set_ylabel("Validation macro F1")
ax2 = ax1.twinx()
ax2.bar(sweep["tau"], sweep["deferral_rate"] * 100, width=0.03, alpha=0.25, color="C1", label="Sent to LLM (%)")
ax2.set_ylabel("Sent to LLM (%)")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
ax1.set_title(f"Threshold selection on validation (chosen τ = {tau_star})")
fig.tight_layout()
fig.savefig(FIG("fig_threshold_curve.png"), dpi=200)

# ------------------------------------------------ E1/E2. main test comparison
yt = y["test"]
main = []
pb = B["test"].argmax(1)
main.append({"model": "TF-IDF + LogReg", **basic_metrics(yt, pb),
             "roc_auc_macro": roc_auc_score(yt, B["test"], multi_class="ovr", average="macro"),
             "deferral_rate": 0.0})
for k in trained:
    pk = np.load(probs_path(k, "test"))
    main.append({"model": C.ENCODERS[k]["name"] + (" (stage 1)" if k == KEY else ""), **basic_metrics(yt, pk.argmax(1)),
                 "roc_auc_macro": roc_auc_score(yt, pk, multi_class="ovr", average="macro"), "deferral_rate": 0.0})
pm = P["test"].argmax(1)
cas_stats = []
for tau in sorted({0.5, 0.6, 0.7, tau_star}):
    pc, st, rv = cascade(P["test"], yt, A["test"], tau, labels, return_review=True)
    assert st["missing_cache"] == 0, "Some deferred test items have no LLM answer - finish s05 first."
    tag = f"Cascade τ={tau}" + (" (chosen)" if tau == tau_star else "")
    main.append({"model": tag, **basic_metrics(yt, pc), "deferral_rate": st["deferral_rate"],
                 "net_corrections": st["net_corrections"], "human_review_rate": st["human_review_rate"]})
    cas_stats.append({"setting": tag, **st})
    if tau == tau_star:
        pred_cas, st_star, rev_star = pc, st, rv
up = with_human(pred_cas, rev_star, yt)
main.append({"model": f"Cascade τ={tau_star} + staff review (upper bound)", **basic_metrics(yt, up),
             "deferral_rate": st_star["deferral_rate"], "human_review_rate": st_star["human_review_rate"]})
pd.DataFrame(main).to_csv(R("table_main_results_test.csv"), index=False)
pd.DataFrame(cas_stats).to_csv(R("table_cascade_stats_test.csv"), index=False)
summary["test_main"] = main
summary["test_cascade_chosen"] = st_star

# encoder comparison table (E2): validation (used for the choice) + test (reported only)
enc_rows = []
val_tbl = pd.read_csv(R("table_encoder_comparison_val.csv")) if os.path.exists(R("table_encoder_comparison_val.csv")) else None
for k in trained:
    pv, pt = np.load(probs_path(k, "val")), np.load(probs_path(k, "test"))
    tr = json.load(open(R(f"{k}_train.json"))) if os.path.exists(R(f"{k}_train.json")) else {}
    enc_rows.append({"encoder": C.ENCODERS[k]["name"], "stage1": k == KEY,
                     "val_macro_f1": f1_score(y["val"], pv.argmax(1), average="macro"),
                     "test_macro_f1": f1_score(yt, pt.argmax(1), average="macro"),
                     "test_accuracy": float((pt.argmax(1) == yt).mean()),
                     "test_ece_calibrated": ece(pt, yt),
                     "params_millions": (tr.get("n_params") or 0) / 1e6,
                     "train_time_min": (tr.get("train_time_s") or 0) / 60,
                     "infer_ms_per_doc": tr.get("test_infer_ms_per_doc"),
                     "share_truncated_test": (tr.get("truncation") or {}).get("test", {}).get("share_truncated")})
pd.DataFrame(enc_rows).to_csv(R("table_encoder_comparison.csv"), index=False)
summary["encoders"] = enc_rows

# per-complaint predictions (used by s08 to fill the web dashboard)
conf_t = P["test"].max(1)
deferred_t = conf_t < tau_star
llm_t = [A["test"].get(i) if deferred_t[i] else None for i in range(len(yt))]


def reason(i):
    if not rev_star[i]:
        return ""
    a = llm_t[i]
    return "llm_none" if a == C.NONE_OPTION else ("llm_invalid" if a not in lab2id else "disagree_low_conf")


pd.DataFrame({
    "complaint_id": D["test"]["complaint_id"], "date": D["test"]["date"],
    "true_label": [labels[k] for k in yt], "bert_label": [labels[k] for k in pm], "confidence": conf_t,
    "llm_label": llm_t, "final_label": [labels[k] for k in pred_cas],
    "review_flag": rev_star, "review_reason": [reason(i) for i in range(len(yt))],
    "team": [team_for(labels[k]) for k in pred_cas],
}).to_csv(R("test_predictions.csv"), index=False)

# ------------------------------------------------ significance
b01 = int(((pm == yt) & (pred_cas != yt)).sum())   # encoder right, cascade wrong
b10 = int(((pm != yt) & (pred_cas == yt)).sum())   # encoder wrong, cascade right
summary["mcnemar"] = {"encoder_right_cascade_wrong": b01, "encoder_wrong_cascade_right": b10,
                      "p_value": binomtest(b10, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0}
rng = np.random.default_rng(C.SEED)
diffs = []
for _ in range(1000):
    i = rng.integers(0, len(yt), len(yt))
    diffs.append(f1_score(yt[i], pred_cas[i], average="macro") - f1_score(yt[i], pm[i], average="macro"))
summary["bootstrap_macro_f1_gain_95ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

# ------------------------------------------------ per-class F1 + confusion matrices
pc_tbl = pd.DataFrame({
    "issue": labels, "test_support": np.bincount(yt, minlength=len(labels)),
    "F1_baseline": f1_score(yt, pb, average=None, labels=range(len(labels))),
    f"F1_{KEY}": f1_score(yt, pm, average=None, labels=range(len(labels))),
    "F1_cascade": f1_score(yt, pred_cas, average=None, labels=range(len(labels)))})
pc_tbl.to_csv(R("table_per_class_f1_test.csv"), index=False)
for name, pr in ((KEY, pm), ("cascade", pred_cas)):
    cm = confusion_matrix(yt, pr, labels=range(len(labels)), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=short).plot(ax=ax, values_format=".2f", xticks_rotation=60,
                                                          colorbar=False, cmap="Blues")
    ax.set_title(f"Row-normalised confusion matrix - {name} (test)")
    fig.tight_layout()
    fig.savefig(FIG(f"fig_confusion_{name}.png"), dpi=200)
cm = confusion_matrix(yt, pm, labels=range(len(labels)))
np.fill_diagonal(cm, 0)
pairs = sorted(((cm[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels))
                if cm[i, j]), reverse=True)[:5]
summary["top_confusions_stage1"] = [{"count": int(c), "true": a, "predicted": b} for c, a, b in pairs]

# ------------------------------------------------ E6. LLM-only reference subset
llm_all = answers(cache, "test", "all")
open_all = answers(open_cache, "test", "all")
if llm_all:
    idx = np.array(sorted(llm_all))
    ys = yt[idx]
    sub = []
    entries = [("TF-IDF + LogReg", pb[idx], 0.0), (ENC_NAME, pm[idx], 0.0),
               (f"Cascade τ={tau_star}", pred_cas[idx], st_star["deferral_rate"] * 100),
               ("Gemini only (all labels)", np.array([lab2id.get(llm_all[i], -1) for i in idx]), 100.0)]
    if open_all and all(i in open_all for i in idx):
        entries.append(("Open LLM only (all labels)", np.array([lab2id.get(open_all[i], -1) for i in idx]), 100.0))
    for name, pr, calls in entries:
        sub.append({"model": name, "n": len(idx), **basic_metrics(ys, pr), "llm_calls_per_100": calls})
    pd.DataFrame(sub).to_csv(R("table_llm_only_subset_test.csv"), index=False)
    summary["llm_only_subset"] = sub

# ------------------------------------------------ E5. ablation top-3 vs all labels
abl = answers(cache, "val", "all")
if abl:
    rows = []
    idx = np.array(sorted(abl))
    yv, top1 = y["val"][idx], P["val"][idx].argmax(1)

    def apply(ans, k, i):
        a = ans.get(i)
        return lab2id[a] if a in lab2id else top1[k]      # None / "None of these" -> keep encoder label

    for mode, ans in (("Top-3 candidates", A["val"]), ("All labels", abl)):
        pr = np.array([apply(ans, k, i) for k, i in enumerate(idx)])
        rows.append({"llm_prompt": mode, "n": len(idx), "accuracy": float((pr == yv).mean()),
                     "macro_f1": f1_score(yv, pr, average="macro"),
                     "fixed": int(((top1 != yv) & (pr == yv)).sum()),
                     "broken": int(((top1 == yv) & (pr != yv)).sum()),
                     "none_of_these": int(sum(ans.get(i) == C.NONE_OPTION for i in idx))})
    rows.append({"llm_prompt": f"{ENC_NAME} alone", "n": len(idx), "accuracy": float((top1 == yv).mean()),
                 "macro_f1": f1_score(yv, top1, average="macro"), "fixed": 0, "broken": 0, "none_of_these": 0})
    topk = np.argsort(-P["val"][idx], axis=1)[:, : C.TOP_K]
    summary["ablation_true_label_in_top3"] = float(np.mean([yv[k] in topk[k] for k in range(len(idx))]))
    pd.DataFrame(rows).to_csv(R("table_ablation_val.csv"), index=False)
    summary["ablation"] = rows

# ------------------------------------------------ E9. ablation with vs without calibration
# Temperature scaling does not change the predicted issue or the top-3, only the confidence.
# (a) same protocol without calibration: sweep tau on validation with raw softmax, apply once to test.
# (b) same number of LLM calls: send the k least confident complaints under each confidence score.
calib_rows = []
raw_sweep = []
for tau in C.TAU_GRID:
    pr, st = cascade(PRAW["val"], y["val"], A["val"], tau, labels)
    if st["missing_cache"] == 0:
        raw_sweep.append({**st, **basic_metrics(y["val"], pr)})
if raw_sweep:
    rs = pd.DataFrame(raw_sweep).sort_values(["macro_f1", "deferral_rate"], ascending=[False, True])
    tau_raw = float(rs.iloc[0]["tau"])
    pr_raw, st_raw = cascade(PRAW["test"], yt, A["test"], tau_raw, labels)
    if st_raw["missing_cache"] == 0:
        calib_rows.append({"setting": f"Without calibration (τ={tau_raw} chosen on val)", **basic_metrics(yt, pr_raw),
                           "deferral_rate": st_raw["deferral_rate"], "net_corrections": st_raw["net_corrections"],
                           "test_ece": ece(PRAW["test"], yt)})
calib_rows.append({"setting": f"With calibration (τ={tau_star} chosen on val)", **basic_metrics(yt, pred_cas),
                   "deferral_rate": st_star["deferral_rate"], "net_corrections": st_star["net_corrections"],
                   "test_ece": ece(P["test"], yt)})
matched = []
for rate in (0.10, 0.20, 0.30, 0.40):
    k = int(round(rate * len(yt)))
    for name, conf in (("calibrated", P["test"].max(1)), ("raw softmax", PRAW["test"].max(1))):
        send = np.argsort(conf)[:k]
        if not all(i in A["test"] for i in send):
            continue
        pr = pm.copy()
        for i in send:
            a = A["test"][i]
            if a in lab2id:
                pr[i] = lab2id[a]
        matched.append({"llm_calls_share": rate, "confidence": name, "macro_f1": f1_score(yt, pr, average="macro"),
                        "accuracy": float((pr == yt).mean())})
pd.DataFrame(calib_rows).to_csv(R("table_calibration_ablation_test.csv"), index=False)
pd.DataFrame(matched).to_csv(R("table_calibration_matched_calls_test.csv"), index=False)
summary["calibration_ablation"] = calib_rows

# ------------------------------------------------ E10. stage 3 review rule
rv_rows = []
for rt in C.REVIEW_TAU_GRID:
    pr, st = cascade(P["test"], yt, A["test"], tau_star, labels, review_tau=rt)
    rv_rows.append({"review_tau": rt, "human_review_rate": st["human_review_rate"],
                    "error_rate_flagged": st["error_rate_flagged"], "error_rate_not_flagged": st["error_rate_not_flagged"],
                    "errors_caught_by_review": st["errors_caught_by_review"],
                    "none_of_these": st["none_of_these"], "invalid_llm": st["invalid_llm"]})
pd.DataFrame(rv_rows).to_csv(R("table_review_rule_test.csv"), index=False)
summary["review_rule"] = rv_rows

# ------------------------------------------------ E11. Gemini vs open LLM as stage 2 (same tau*)
open_top3 = answers(open_cache, "test", "top3")
need = np.where(conf_t < tau_star)[0]
if open_top3 and all(i in open_top3 for i in need):
    po, so = cascade(P["test"], yt, open_top3, tau_star, labels)
    lat_open = [r["latency_s"] for (s, m, c), r in open_cache.items() if m == "top3" and r.get("latency_s")]
    model_open = next(iter(open_cache.values()))["model"]
    rows = []
    for name, pr, st, lat in ((f"Gemini ({C.GEMINI_MODEL})", pred_cas, st_star, None),
                              (f"Open LLM ({model_open})", po, so, lat_open)):
        rows.append({"stage2_llm": name, **basic_metrics(yt, pr), "fixed": st["fixed"], "broken": st["broken"],
                     "net_corrections": st["net_corrections"], "none_of_these": st["none_of_these"],
                     "invalid": st["invalid_llm"],
                     "latency_p50_s": float(np.percentile(lat, 50)) if lat else None,
                     "latency_p95_s": float(np.percentile(lat, 95)) if lat else None})
    pd.DataFrame(rows).to_csv(R("table_llm_comparison_test.csv"), index=False)
    summary["llm_comparison"] = rows
else:
    print("Open-LLM comparison skipped (run s05b_open_llm.py, then s06 again).")

# ------------------------------------------------ E7. LLM calls: batches, tokens, validity
recs = [r for r in cache.values() if r["mode"] == "top3"]
calls = {}
for r in recs:   # one entry per API call (records of one batch share latency and usage)
    calls[(r.get("batch_latency_s"), json.dumps(r.get("usage"), sort_keys=True))] = r
call_lat = np.array([r.get("batch_latency_s") or r["latency_s"] for r in calls.values() if r.get("latency_s")])
tin = [r["usage"].get("in") for r in calls.values() if (r.get("usage") or {}).get("in")]
tout = [r["usage"].get("out") for r in calls.values() if (r.get("usage") or {}).get("out")]
summary["llm_calls"] = {
    "complaints": len(recs), "api_calls": len(calls),
    "batch_size": int(np.median([r.get("batch_size", 1) for r in recs])) if recs else None,
    "invalid_answer_rate": float(np.mean([r["answer"] is None for r in recs])) if recs else None,
    "none_of_these_rate": float(np.mean([r["answer"] == C.NONE_OPTION for r in recs])) if recs else None,
    "call_latency_p50_s": float(np.percentile(call_lat, 50)) if len(call_lat) else None,
    "call_latency_p95_s": float(np.percentile(call_lat, 95)) if len(call_lat) else None,
    "mean_input_tokens_per_call": float(np.mean(tin)) if tin else None,
    "mean_output_tokens_per_call": float(np.mean(tout)) if tout else None}

# ------------------------------------------------ E8. batched vs one-per-call answers (same complaints)
both = [k for k in single if k in cache]
if both:
    def correct(rec, k):
        return rec["answer"] in lab2id and lab2id[rec["answer"]] == y[k[0]][row_of[k[0]][k[2]]]
    ag = np.mean([single[k]["answer"] == cache[k]["answer"] for k in both])
    acc_s = np.mean([correct(single[k], k) for k in both])
    acc_b = np.mean([correct(cache[k], k) for k in both])
    inv_s = np.mean([single[k]["answer"] is None for k in both])
    inv_b = np.mean([cache[k]["answer"] is None for k in both])
    sl = [single[k]["latency_s"] for k in both if single[k].get("latency_s")]
    summary["single_vs_batch"] = {"n": len(both), "agreement": float(ag), "accuracy_single": float(acc_s),
                                  "accuracy_batch": float(acc_b), "invalid_single": float(inv_s),
                                  "invalid_batch": float(inv_b),
                                  "single_call_latency_p50_s": float(np.percentile(sl, 50)) if sl else None,
                                  "single_call_latency_p95_s": float(np.percentile(sl, 95)) if sl else None}
    pd.DataFrame([{"prompting": "One complaint per call (web app)", "n": len(both), "accuracy": acc_s, "invalid": inv_s},
                  {"prompting": f"Batched ({summary['llm_calls']['batch_size']} per call)", "n": len(both),
                   "accuracy": acc_b, "invalid": inv_b, "agreement_with_single": ag}]
                 ).to_csv(R("table_single_vs_batch.csv"), index=False)

# ------------------------------------------------ figure: quality vs LLM use (test, for illustration)
pts = []
for tau in C.TAU_GRID:
    pr, st = cascade(P["test"], yt, A["test"], tau, labels)
    if st["missing_cache"] == 0:
        pts.append((st["deferral_rate"] * 100, f1_score(yt, pr, average="macro")))
if pts:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label="Cascade (τ from 0.30 to 0.95)")
    ax.scatter([0], [f1_score(yt, pm, average="macro")], color="grey", zorder=3, label=f"{ENC_NAME} alone")
    ax.scatter([0], [f1_score(yt, pb, average="macro")], color="black", marker="x", zorder=3, label="TF-IDF + LogReg")
    ax.scatter([st_star["deferral_rate"] * 100], [f1_score(yt, pred_cas, average="macro")], s=120,
               facecolors="none", edgecolors="red", zorder=4, label=f"Chosen τ* = {tau_star}")
    ax.set_xlabel("Complaints sent to the LLM (%)")
    ax.set_ylabel("Test macro F1")
    ax.set_title("Quality vs LLM use (test set; τ* was chosen on validation)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG("fig_quality_vs_llm_use.png"), dpi=200)

json.dump(summary, open(R("summary.json"), "w"), indent=2, default=float)
print(pd.DataFrame(main).round(4).to_string(index=False))
print(json.dumps({k: summary.get(k) for k in ("stage1", "tau_star", "mcnemar", "bootstrap_macro_f1_gain_95ci",
                                          "single_vs_batch", "llm_calls")}, indent=2, default=float))
