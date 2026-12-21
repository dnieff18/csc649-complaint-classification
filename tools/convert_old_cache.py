"""Plan B only (short on time): reuse Gemini answers from the OLD version of the project.

Old cache files stored answers by row number; version 2 stores them by Complaint ID. This script adds
the Complaint ID to every old record, using the CURRENT data/val.csv and data/test.csv, and writes the
version-2 cache files. Use it ONLY if you did NOT rerun s01 (the dataset must be exactly the old one).

Usage (from the project folder):  python tools/convert_old_cache.py
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

ids = {s: pd.read_csv(os.path.join(C.DATA_DIR, f"{s}.csv"), dtype={"complaint_id": str})["complaint_id"].tolist()
       for s in ("val", "test")}
pairs = [("gemini_batch_cache.jsonl", C.LLM_CACHE_FILE), ("gemini_cache.jsonl", C.LLM_SINGLE_CACHE_FILE)]
for old, new in pairs:
    src, dst = os.path.join(C.CACHE_DIR, old), os.path.join(C.CACHE_DIR, new)
    if not os.path.exists(src):
        print("not found (skipped):", src)
        continue
    n = 0
    with open(src) as f, open(dst, "a") as g:
        for line in f:
            r = json.loads(line)
            if "cid" in r:
                continue
            i = int(r["idx"])
            if i >= len(ids[r["split"]]):
                raise SystemExit("Row number out of range - the dataset changed, so the old cache cannot be used.")
            r["cid"] = ids[r["split"]][i]
            r.setdefault("allow_none", False)
            g.write(json.dumps(r) + "\n")
            n += 1
    print(f"{old} -> {new}: {n} records")
print("Done. The old answers had no 'None of these' option; say this in the report if you use Plan B.")
