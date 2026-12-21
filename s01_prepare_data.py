"""Step 1 - build the deduplicated, time-split issue dataset from the CFPB database.
Training starts on 24 Aug 2023, when the CFPB changed its issue options (see config.py).

Usage:  python s01_prepare_data.py --csv data/complaints.csv
Pass 1 counts issues per period; pass 2 keeps a random over-sample of the chosen
labels; then text is cleaned, exact and near duplicates are removed across ALL
splits (earliest copy kept, so later copies cannot leak into val/test), and each
split is down-sampled to its target size with the original class proportions.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

import config as C
from common import clean_text, norm_for_dedup

CANON = ["Date received", "Product", "Issue", "Consumer complaint narrative", "Complaint ID"]


def detect_columns(path):
    """Map the file's real header names to the canonical names (the CFPB export
    has renamed columns over time, e.g. the narrative column)."""
    hdr = pd.read_csv(path, nrows=0).columns.tolist()
    low = {c: c.lower().strip() for c in hdr}

    def find(exact, must, avoid=("sub",)):
        for c in hdr:
            if low[c] == exact:
                return c
        for c in hdr:
            if all(k in low[c] for k in must) and not any(a in low[c] for a in avoid):
                return c
        raise SystemExit(f"Cannot find a column like {must}. Header is: {hdr}")

    found = {
        find("date received", ["date"], ("sub", "sent")): "Date received",
        find("product", ["product"]): "Product",
        find("issue", ["issue"]): "Issue",
        find("consumer complaint narrative", ["narrative"], ()): "Consumer complaint narrative",
        find("complaint id", ["id"], ("sub", "zip")): "Complaint ID",
    }
    print("Column mapping:", found)
    return found


import glob as _glob


def list_files(pattern):
    files = sorted(f for f in _glob.glob(pattern, recursive=True) if f.lower().endswith(".csv"))
    if not files:
        raise SystemExit(f"No CSV files match {pattern}")
    print(f"{len(files)} CSV file(s):", *files, sep="\n  ")
    return files
PERIODS = {"train": C.TRAIN_PERIOD, "val": C.VAL_PERIOD, "test": C.TEST_PERIOD}
TARGET = {"train": C.N_TRAIN, "val": C.N_VAL, "test": C.N_TEST}


def period_of(dates):
    out = pd.Series(index=dates.index, dtype="object")
    for name, (a, b) in PERIODS.items():
        out[(dates >= a) & (dates <= b)] = name
    return out


def product_filter(ch):
    """Optional: keep one product family only (config.PRODUCT_FILTER)."""
    if not C.PRODUCT_FILTER:
        return ch
    return ch[ch["Product"].fillna("").str.lower().str.contains(C.PRODUCT_FILTER.lower(), regex=False)]


def chunks(pattern):
    for path in list_files(pattern):
        colmap = detect_columns(path)
        for ch in pd.read_csv(path, usecols=list(colmap), chunksize=200_000, dtype=str,
                              on_bad_lines="skip", encoding_errors="replace"):
            ch = ch.rename(columns=colmap)
            # normalise dates to YYYY-MM-DD whatever format the export uses
            ch["Date received"] = pd.to_datetime(ch["Date received"], errors="coerce",
                                                 format="mixed").dt.strftime("%Y-%m-%d")
            yield ch


def main(path):
    """path: one CSV or a glob pattern matching several CSV files."""
    rng = np.random.default_rng(C.SEED)
    # ---------------- pass 1: count issues per period
    counts = {k: Counter() for k in PERIODS}
    raw_total = 0
    for ch in chunks(path):
        raw_total += len(ch)
        ch = ch[ch["Consumer complaint narrative"].notna()]
        ch = ch[ch["Consumer complaint narrative"].str.len() >= C.MIN_CHARS]
        ch = product_filter(ch)
        per = period_of(ch["Date received"])
        for k in PERIODS:
            counts[k].update(ch.loc[per == k, "Issue"].dropna())
    labels = [l for l, _ in counts["train"].most_common(40)
              if counts["val"][l] >= 50 and counts["test"][l] >= 50][: C.N_LABELS]
    print("Labels:", *labels, sep="\n  ")
    pool_size = {k: sum(counts[k][l] for l in labels) for k in PERIODS}
    keep_p = {k: min(1.0, 3 * TARGET[k] / max(1, pool_size[k])) for k in PERIODS}

    # ---------------- pass 2: keep a random over-sample of the chosen labels
    parts = []
    for ch in chunks(path):
        ch = ch[ch["Issue"].isin(labels) & ch["Consumer complaint narrative"].notna()]
        ch = ch[ch["Consumer complaint narrative"].str.len() >= C.MIN_CHARS]
        ch = product_filter(ch)
        ch = ch.assign(split=period_of(ch["Date received"])).dropna(subset=["split"])
        p = ch["split"].map(keep_p).astype(float).values
        parts.append(ch[rng.random(len(ch)) < p])
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"Consumer complaint narrative": "raw", "Issue": "label",
                            "Date received": "date", "Complaint ID": "complaint_id"})
    df["text"] = df["raw"].map(clean_text)
    df = df.sort_values("date").reset_index(drop=True)
    n_before = len(df)

    # ---------------- exact duplicates (after normalisation)
    df["norm"] = df["text"].map(norm_for_dedup)
    df = df.drop_duplicates("norm", keep="first").reset_index(drop=True)
    n_after_exact = len(df)

    # ---------------- near duplicates with MinHash LSH (revised / re-filed narratives)
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=C.NEAR_DUP_THRESHOLD, num_perm=64)
    keep = []
    for i, t in enumerate(df["norm"]):
        w = t.split()
        sh = {" ".join(w[j:j + 5]) for j in range(max(1, len(w) - 4))}
        m = MinHash(num_perm=64, seed=C.SEED)
        for s in sh:
            m.update(s.encode())
        if lsh.query(m):
            continue                    # a near-identical earlier narrative exists
        lsh.insert(str(i), m)
        keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    n_after_near = len(df)

    # ---------------- proportional (stratified) down-sampling per split
    out = {}
    for k in PERIODS:
        d = df[df["split"] == k]
        frac = min(1.0, TARGET[k] / len(d))
        d = d.groupby("label", group_keys=False).sample(frac=frac, random_state=C.SEED)
        out[k] = d.sample(frac=1, random_state=C.SEED)[["complaint_id", "date", "Product", "label", "text"]]
        out[k].to_csv(os.path.join(C.DATA_DIR, f"{k}.csv"), index=False)

    with open(os.path.join(C.DATA_DIR, "labels.json"), "w") as f:
        json.dump(labels, f, indent=2)

    report = {
        "raw_rows_in_file": raw_total,
        "labels": labels,
        "pool_with_narrative_in_labels": pool_size,
        "oversampled_rows": n_before,
        "removed_exact_duplicates": n_before - n_after_exact,
        "removed_near_duplicates": n_after_exact - n_after_near,
        "split_sizes": {k: len(v) for k, v in out.items()},
        "label_counts": {k: v["label"].value_counts().to_dict() for k, v in out.items()},
        "median_words": {k: int(v["text"].str.split().str.len().median()) for k, v in out.items()},
        # words, not tokens: the token-level truncation share is measured in s03 with the real tokenizer
        "share_over_512_words": {k: float((v["text"].str.split().str.len() > 512).mean()) for k, v in out.items()},
        "periods": PERIODS, "product_filter": C.PRODUCT_FILTER,
    }
    with open(os.path.join(C.RES_DIR, "data_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    tbl = pd.DataFrame(report["label_counts"]).fillna(0).astype(int)
    tbl["total"] = tbl.sum(axis=1)
    tbl.sort_values("total", ascending=False).to_csv(os.path.join(C.RES_DIR, "table_label_counts.csv"))
    print(json.dumps({k: report[k] for k in ("split_sizes", "removed_exact_duplicates",
                                             "removed_near_duplicates")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(C.DATA_DIR, "complaints.csv"),
                    help="a CSV path or a glob such as '/content/cfpb/**/*.csv'")
    main(ap.parse_args().csv)
