"""Step 8 - load the classified test set (Jul-Dec 2025) into the web app's database, so the
dashboard shows real weekly trends, spike alerts and a state map from day one.

Uses results/test_predictions.csv from s06 (no model or API calls). The consumer's state is
looked up by Complaint ID in the CFPB archive files; the dataset itself is not changed.
Usage:  python s08_dashboard_data.py --archive '/content/cfpb/**/*.csv'
"""
import argparse
import glob
import os
import shutil
import sys
import tempfile

import pandas as pd

import config as C

sys.path.insert(0, os.path.join(C.ROOT, "app"))
import db  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--archive", default="/content/cfpb/**/*.csv", help="CFPB archive CSVs, for the State column")
ap.add_argument("--reset", action="store_true", help="delete previously loaded batch rows first")
a = ap.parse_args()

pred = pd.read_csv(os.path.join(C.RES_DIR, "test_predictions.csv"), dtype={"complaint_id": str})
test = pd.read_csv(os.path.join(C.DATA_DIR, "test.csv"), dtype={"complaint_id": str})
pred = pred.merge(test[["complaint_id", "text"]], on="complaint_id", how="left")

# State by Complaint ID from the archive (optional)
ids = set(pred["complaint_id"])
states = {}
files = sorted(f for f in glob.glob(a.archive, recursive=True) if f.lower().endswith(".csv"))
for f in files:
    hdr = pd.read_csv(f, nrows=0).columns
    idc = next((c for c in hdr if c.lower().strip() == "complaint id"), None)
    stc = next((c for c in hdr if c.lower().strip() == "state"), None)
    if not idc or not stc:
        continue
    for ch in pd.read_csv(f, usecols=[idc, stc], dtype=str, chunksize=500_000):
        ch = ch[ch[idc].isin(ids)]
        states.update(dict(zip(ch[idc], ch[stc])))
print(f"State found for {len(states)} of {len(ids)} test complaints ({len(files)} archive files read)")
pred["state"] = pred["complaint_id"].map(states)

# build in a local temp file (SQLite is slow and fragile on a Drive mount), then copy into app/
target = db.DB_PATH
tmp = os.path.join(tempfile.gettempdir(), "complaints_build.db")
if os.path.exists(target):
    shutil.copy(target, tmp)
elif os.path.exists(tmp):
    os.remove(tmp)
db.DB_PATH = tmp
con = db.connect()
if a.reset:
    con.execute("DELETE FROM complaints WHERE source = 'batch'")
    con.commit()
done = {r[0] for r in con.execute("SELECT external_id FROM complaints WHERE source = 'batch'")}
n = 0
for r in pred.itertuples(index=False):
    if r.complaint_id in done:
        continue
    llm = r.llm_label if isinstance(r.llm_label, str) else None
    res = {"bert_label": r.bert_label, "confidence": float(r.confidence), "llm_reviewed": llm is not None,
           "llm_label": llm, "final_label": r.final_label, "review_flag": bool(r.review_flag),
           "review_reason": r.review_reason if isinstance(r.review_reason, str) else "", "team": r.team}
    db.insert(con, narrative=r.text, result=res, source="batch", external_id=r.complaint_id,
              state=r.state if isinstance(r.state, str) else None, created_at=f"{r.date} 12:00:00",
              commit=False)
    n += 1
con.commit()
con.close()
shutil.copy(tmp, target)
print(f"Loaded {n} complaints into {target}")
