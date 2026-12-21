"""Step 5b - the same stage 2, but with an OPEN LLM that runs on the Colab GPU (no API, no data
leaves the machine). Run it AFTER s06 has chosen the threshold tau* (it reads results/summary.json).

How the open LLM answers: instead of generating free text, the model scores every allowed option
(the top-3 issues + "None of these") and the option with the highest average token log-probability
is its answer. This can never produce an invalid answer, and it is deterministic.

Jobs: (1) every TEST complaint deferred at tau*  (top-3 + "None of these")
      (2) the same stratified LLM-only subset as Gemini (all 8 issues)
Resumable cache: llm_cache/open_llm_cache_v2.jsonl. Then run s06 again: it adds the comparison
Gemini vs open LLM at the same tau*.

Usage:  python s05b_open_llm.py --max_items 3000
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C
from common import append_cache, build_prompt, load_cache, prepare_candidates, probs_path, stage1_key

CACHE = os.path.join(C.CACHE_DIR, C.OPEN_LLM_CACHE_FILE)
labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
te = pd.read_csv(os.path.join(C.DATA_DIR, "test.csv"), dtype={"complaint_id": str})
P = np.load(probs_path(stage1_key(), "test"))
summ = os.path.join(C.RES_DIR, "summary.json")
if not os.path.exists(summ):
    raise SystemExit("Run s06_evaluate.py first (it chooses tau*).")
TAU = json.load(open(summ))["tau_star"]


def load_model():
    for name in (C.OPEN_LLM_MODEL, C.OPEN_LLM_FALLBACK):
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(
                name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None).eval()
            print("Loaded", name)
            return name, tok, model
        except Exception as e:
            print(f"Could not load {name}: {str(e)[:150]}")
    raise SystemExit("No open LLM could be loaded.")


@torch.no_grad()
def choose(tok, model, text, cands):
    """Score each option as the assistant's reply; return the best option and the time taken."""
    t0 = time.perf_counter()
    msgs = [{"role": "user", "content": build_prompt(text[: C.OPEN_LLM_MAX_CHARS], cands)}]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre = tok(prefix, add_special_tokens=False)["input_ids"]
    scores = []
    for b in range(0, len(cands), 4):                  # at most 4 sequences at once (T4 memory)
        part = cands[b: b + 4]
        opts = [tok(c, add_special_tokens=False)["input_ids"] for c in part]
        seqs = [pre + o for o in opts]
        L = max(len(s) for s in seqs)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=model.device)
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=model.device)
        logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), -1)
        for r, o in enumerate(opts):
            pos = range(len(pre) - 1, len(pre) - 1 + len(o))     # logits at t predict token t+1
            lp = [logp[r, p, o[k]].item() for k, p in enumerate(pos)]
            scores.append(float(np.mean(lp)))
    return cands[int(np.argmax(scores))], time.perf_counter() - t0


def main(max_items):
    deferred = np.where(P.max(1) < TAU)[0]
    frac = min(1.0, C.LLM_ONLY_SUBSET / len(te))
    sub = te.groupby("label", group_keys=False).sample(frac=frac, random_state=C.SEED).index
    todo = [("test", "top3", int(i)) for i in deferred] + [("test", "all", int(i)) for i in sorted(sub)]
    cache = load_cache(CACHE)
    todo = [j for j in todo if (j[0], j[1], str(te["complaint_id"].iloc[j[2]])) not in cache]
    print(f"tau* = {TAU}; deferred test complaints: {len(deferred)}; remaining jobs: {len(todo)}")
    if not todo:
        return
    name, tok, model = load_model()
    for n, (s, m, i) in enumerate(todo[:max_items], start=1):
        cid = str(te["complaint_id"].iloc[i])
        base = [labels[k] for k in np.argsort(-P[i])[: C.TOP_K]] if m == "top3" else list(labels)
        cands = prepare_candidates(base, cid, allow_none=(m == "top3"))
        ans, dt = choose(tok, model, te["text"].iloc[i], cands)
        append_cache(CACHE, {"split": s, "mode": m, "idx": i, "cid": cid, "answer": ans,
                             "candidates": cands, "latency_s": dt, "model": name, "tau": TAU})
        if n % 50 == 0:
            print(f"{n} done ({dt:.2f} s for the last one)")
    print("Finished this session. Run again if jobs remain, then rerun s06_evaluate.py.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_items", type=int, default=100000)
    main(ap.parse_args().max_items)
