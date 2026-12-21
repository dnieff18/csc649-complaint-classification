"""Step 5 - query Gemini for every needed complaint and cache the answers (jsonl).

The free tier allows about 500 requests per day, so complaints are sent in batches of
LLM_BATCH (default 20) per request. Resumable: run it again (e.g. after the daily quota
resets) and it continues where it stopped. Answers are stored by Complaint ID, so a cache
from an older dataset can never be matched to the wrong complaint.

Jobs (in this order):
  1. val  / top3 : every validation complaint with stage-1 confidence < TAU_MAX
                   (top-3 issues + "None of these")
  2. test / top3 : the same for the test set
  3. test / all  : stratified LLM-only reference subset (all 8 issues, no "None" option)
  4. val  / all  : ablation subset (deferred items, all 8 issues + "None of these")
  5. single      : SINGLE_CHECK_N deferred test complaints sent ONE per request
                   (the method the web app uses), to compare with the batched answers
Because answers for every complaint below TAU_MAX are cached, any threshold in the grid
can be evaluated offline later without new API calls.

Usage:  python s05_llm_cache.py --dry_run          (only counts)
        python s05_llm_cache.py --test_model       (one request, checks key and model ID)
        python s05_llm_cache.py --max_calls 480
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import config as C
from common import (append_cache, gemini_classify, gemini_classify_batch, load_cache, make_client,
                    probs_path, stage1_key)

CACHE = os.path.join(C.CACHE_DIR, C.LLM_CACHE_FILE)
SINGLE = os.path.join(C.CACHE_DIR, C.LLM_SINGLE_CACHE_FILE)
labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
df = {s: pd.read_csv(os.path.join(C.DATA_DIR, f"{s}.csv"), dtype={"complaint_id": str}) for s in ("val", "test")}
KEY = stage1_key()
P = {s: np.load(probs_path(KEY, s)) for s in ("val", "test")}
rng = np.random.default_rng(C.SEED)


def cid(s, i):
    return str(df[s]["complaint_id"].iloc[i])


def jobs():
    out = []
    for s in ("val", "test"):
        idx = np.where(P[s].max(1) < C.TAU_MAX)[0]
        out += [(s, "top3", int(i)) for i in idx]
    # LLM-only reference: stratified subset of the test set
    frac = min(1.0, C.LLM_ONLY_SUBSET / len(df["test"]))
    sub = df["test"].groupby("label", group_keys=False).sample(frac=frac, random_state=C.SEED).index
    out += [("test", "all", int(i)) for i in sorted(sub)]
    # ablation: deferred-range validation items, all labels offered
    pool = np.where(P["val"].max(1) < 0.70)[0]
    abl = rng.choice(pool, size=min(C.ABLATION_SUBSET, len(pool)), replace=False)
    out += [("val", "all", int(i)) for i in sorted(abl)]
    return out


def single_jobs():
    idx = np.where(P["test"].max(1) < 0.70)[0]
    pick = np.random.default_rng(C.SEED + 1).choice(idx, size=min(C.SINGLE_CHECK_N, len(idx)), replace=False)
    return [("test", "top3", int(i)) for i in sorted(pick)]


def candidates(s, m, i):
    return [labels[k] for k in np.argsort(-P[s][i])[: C.TOP_K]] if m == "top3" else list(labels)


def allow_none(s, m):
    # the LLM-only reference must always give an issue; every other job may say "None of these"
    return not (s == "test" and m == "all")


def is_quota(usage):
    err = usage.get("error", "").lower()
    return any(k in err for k in ("quota", "resource_exhausted", "429", "per day"))


def main(max_calls, dry_run, batch, test_model):
    if test_model:
        client = make_client()
        ans, lat, usage = gemini_classify(client, df["test"]["text"].iloc[0], candidates("test", "top3", 0), retries=1)
        print(f"Model {C.GEMINI_MODEL} answered: {ans!r} in {lat} s, usage {usage}")
        print("OK - the key and model work." if ans else "No valid answer - check GEMINI_MODEL and the key.")
        return
    todo_all, single_all = jobs(), single_jobs()
    cache, single_cache = load_cache(CACHE), load_cache(SINGLE)
    todo = [j for j in todo_all if (j[0], j[1], cid(j[0], j[2])) not in cache]
    todo_single = [j for j in single_all if (j[0], j[1], cid(j[0], j[2])) not in single_cache]
    summary = {}
    for s, m, _ in todo_all:
        summary[f"{s}/{m}"] = summary.get(f"{s}/{m}", 0) + 1
    summary["single_check"] = len(single_all)
    n_calls = -(-len(todo) // batch) + len(todo_single)
    print("Stage-1 encoder:", KEY, "| jobs:", summary, "| remaining batched items:", len(todo),
          "| remaining single calls:", len(todo_single), f"| about {n_calls} API calls left")
    json.dump({"stage1": KEY, "jobs": summary, "remaining": len(todo), "remaining_single": len(todo_single),
               "remaining_calls": n_calls, "batch_size": batch, "model": C.GEMINI_MODEL},
              open(os.path.join(C.RES_DIR, "llm_jobs.json"), "w"), indent=2)
    if dry_run:
        return
    client = make_client()
    calls = items_done = 0
    groups = {}                      # batches never mix splits or modes
    for j in todo:
        groups.setdefault(j[:2], []).append(j)
    for (s, m), js in groups.items():
        for b in range(0, len(js), batch):
            if calls >= max_calls:
                print(f"Reached --max_calls {max_calls}. Run again to continue.")
                return
            chunk = js[b: b + batch]
            items = [(cid(s, i), df[s]["text"].iloc[i], candidates(s, m, i), allow_none(s, m)) for _, _, i in chunk]
            answers, lat, usage = gemini_classify_batch(client, items)
            if answers is None:
                print("Quota reached - run this cell again after the daily reset." if is_quota(usage)
                      else "API call failed - stopping; rerun later to retry the remaining items.")
                print(f"This session: {calls} calls, {items_done} complaints. Remaining: {len(todo) - items_done}")
                return
            for _, _, i in chunk:
                append_cache(CACHE, {"split": s, "mode": m, "idx": i, "cid": cid(s, i),
                                     "answer": answers.get(cid(s, i)), "candidates": candidates(s, m, i),
                                     "allow_none": allow_none(s, m), "latency_s": lat / len(chunk),
                                     "batch_latency_s": lat, "batch_size": len(chunk), "usage": usage,
                                     "model": C.GEMINI_MODEL})
            calls += 1
            items_done += len(chunk)
            missing = sum(answers.get(cid(s, i)) is None for _, _, i in chunk)
            if calls % 10 == 0 or missing:
                print(f"{calls} calls, {items_done} complaints done (this batch: {missing} invalid/missing)")
            time.sleep(C.REQUEST_PAUSE_S)
    # one-per-call check (same method as the web app)
    for s, m, i in todo_single:
        if calls >= max_calls:
            print(f"Reached --max_calls {max_calls}. Run again to continue.")
            return
        ans, lat, usage = gemini_classify(client, df[s]["text"].iloc[i], candidates(s, m, i), seed_key=cid(s, i))
        if lat is None and is_quota(usage):
            print("Quota reached - run this cell again after the daily reset.")
            return
        append_cache(SINGLE, {"split": s, "mode": m, "idx": i, "cid": cid(s, i), "answer": ans,
                              "candidates": candidates(s, m, i), "allow_none": True, "latency_s": lat,
                              "usage": usage, "model": C.GEMINI_MODEL})
        calls += 1
        time.sleep(C.REQUEST_PAUSE_S)
    print(f"Finished this session: {calls} calls. Batched remaining: {max(0, len(todo) - items_done)}. "
          "Run with --dry_run to confirm 'remaining: 0'.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_calls", type=int, default=480)
    ap.add_argument("--batch", type=int, default=C.LLM_BATCH)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--test_model", action="store_true")
    a = ap.parse_args()
    main(a.max_calls, a.dry_run, a.batch, a.test_model)
