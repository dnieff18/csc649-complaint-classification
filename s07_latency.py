"""Step 7 - end-to-end latency of the deployed pipeline (same code path as the Flask app).
Runs N test complaints one at a time and reports mean / p50 / p95 seconds,
split into encoder-only and LLM-reviewed requests.
Usage:  python s07_latency.py --n 100 --device cpu     (cpu = a typical laptop server)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import config as C
from pipeline import CascadePipeline

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()

pipe = CascadePipeline(device=a.device)
te = pd.read_csv(os.path.join(C.DATA_DIR, "test.csv")).sample(a.n, random_state=C.SEED)
pipe.predict("warm-up request to load weights")
rows = [pipe.predict(t) for t in te["text"]]
df = pd.DataFrame(rows)
out = {"device": a.device, "n": a.n, "tau": pipe.tau}
for name, d in (("all", df), ("encoder_only", df[~df["llm_called"]]), ("llm_called", df[df["llm_called"]])):
    if len(d):
        s = d["total_s"].values
        out[name] = {"n": len(d), "mean_s": float(s.mean()), "p50_s": float(np.percentile(s, 50)),
                     "p95_s": float(np.percentile(s, 95))}
json.dump(out, open(os.path.join(C.RES_DIR, f"latency_{a.device}.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
