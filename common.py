"""Shared helpers: text cleaning, metrics, cascade logic and the Gemini call."""
import json
import os
import random
import re
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import config as C

# ---------------------------------------------------------------- text
_DATE = re.compile(r"\bXX/XX/(?:XXXX|\d{2,4})\b")
_MASK = re.compile(r"\bX{2,}\b(?:[\s/-]*\bX{2,}\b)*")
_MONEY = re.compile(r"\{\$([\d,\.]+)\}")


def clean_text(t: str) -> str:
    """Replace CFPB redaction masks with readable tokens; keep case and stop words
    (pre-trained models were trained on natural text)."""
    t = str(t)
    t = _DATE.sub(" [DATE] ", t)
    t = _MASK.sub(" [REDACTED] ", t)
    t = _MONEY.sub(r"$\1", t)
    return re.sub(r"\s+", " ", t).strip()


def norm_for_dedup(t: str) -> str:
    t = t.lower()
    t = re.sub(r"\[(?:date|redacted)\]", " ", t)
    t = re.sub(r"[^a-z ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- metrics
def basic_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, y, n_bins=15):
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


# ---------------------------------------------------------------- stage 1 helpers
def stage1_key():
    """The encoder chosen as stage 1 in s04 (higher validation macro F1). Defaults to ModernBERT."""
    path = os.path.join(C.RES_DIR, "encoder_choice.json")
    if os.path.exists(path):
        return json.load(open(path))["stage1"]
    return "modernbert"


def probs_path(key, split, calibrated=True):
    return os.path.join(C.OUT_DIR, f"{key}_probs_{split}.npy" if calibrated else f"{key}_logits_{split}.npy")


def team_for(label):
    """Route an issue to the team that handles it (keyword rules in config.TEAM_RULES)."""
    low = (label or "").lower()
    for words, team in C.TEAM_RULES:
        if any(w in low for w in words):
            return team
    return C.DEFAULT_TEAM


# ---------------------------------------------------------------- cascade
def cascade(probs, y_true, llm_answers, tau, labels, review_tau=C.REVIEW_TAU, return_review=False):
    """Three-stage cascade on a whole split.
    probs: (n, k) probabilities. llm_answers: dict row index -> label name, NONE_OPTION or None.
    Stage 1: the encoder decides when its confidence >= tau.
    Stage 2: otherwise the LLM picks one of the top-k issues (or says "None of these").
    Stage 3: a complaint is flagged for staff review when the LLM says "None of these",
             gives no valid answer, or disagrees with the encoder while confidence < review_tau.
             A flagged complaint keeps a suggested label (the LLM's choice, else the encoder's) until staff decide.
    Returns predictions and statistics (and the review mask if return_review=True)."""
    top1 = probs.argmax(1)
    conf = probs.max(1)
    lab2id = {l: i for i, l in enumerate(labels)}
    pred = top1.copy()
    review = np.zeros(len(y_true), dtype=bool)
    deferred = np.where(conf < tau)[0]
    fixed = broken = invalid = missing = none_ans = disagree_review = 0
    in_topk = 0
    for i in deferred:
        topk = np.argsort(-probs[i])[: C.TOP_K]
        in_topk += int(y_true[i] in topk)
        if i not in llm_answers:
            missing += 1
            continue
        ans = llm_answers[i]
        if ans == C.NONE_OPTION:
            none_ans += 1
            review[i] = True
            continue
        if ans is None or ans not in lab2id:
            invalid += 1          # keep the encoder's label, ask staff
            review[i] = True
            continue
        new = lab2id[ans]
        if new != top1[i]:
            if conf[i] < review_tau:
                disagree_review += 1
                review[i] = True
            if top1[i] == y_true[i]:
                broken += 1
            elif new == y_true[i]:
                fixed += 1
        pred[i] = new
    n = len(y_true)
    wrong = pred != y_true
    stats = {
        "tau": tau,
        "deferral_rate": len(deferred) / n,
        "coverage": 1 - len(deferred) / n,   # share decided by the encoder alone
        "fixed": fixed, "broken": broken, "net_corrections": fixed - broken,
        "none_of_these": none_ans, "invalid_llm": invalid, "missing_cache": missing,
        "human_review_rate": float(review.mean()),
        "review_by_disagreement": disagree_review,
        # how useful the review flag is: share of flagged items that are really wrong,
        # and share of all remaining errors that the flag catches
        "error_rate_flagged": float(wrong[review].mean()) if review.any() else 0.0,
        "error_rate_not_flagged": float(wrong[~review].mean()) if (~review).any() else 0.0,
        "errors_caught_by_review": float((wrong & review).sum() / max(1, wrong.sum())),
        "topk_contains_true": in_topk / max(1, len(deferred)),
    }
    if return_review:
        return pred, stats, review
    return pred, stats


def with_human(pred, review, y_true):
    """Upper bound: predictions if staff correct every flagged complaint."""
    out = pred.copy()
    out[review] = y_true[review]
    return out


# ---------------------------------------------------------------- Gemini
def make_client():
    from google import genai
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY first (Colab: Secrets panel).")
    return genai.Client(api_key=key)


def prepare_candidates(candidates, seed_key, allow_none):
    """Shuffle the real labels with a fixed seed (so the LLM cannot copy the encoder's ranking,
    i.e. avoid position bias) and put "None of these" last when allowed."""
    c = [x for x in candidates if x != C.NONE_OPTION]
    random.Random(str(seed_key)).shuffle(c)
    if allow_none:
        c.append(C.NONE_OPTION)
    return c


def build_prompt(text, candidates):
    opts = "\n".join(f"- {c}" for c in candidates)
    none_line = (f'If none of the categories fits the main problem, reply "{C.NONE_OPTION}".\n'
                 if C.NONE_OPTION in candidates else "")
    return (
        "You classify U.S. consumer financial complaints submitted to the CFPB.\n"
        "Choose the ONE issue category that best describes the consumer's main problem.\n"
        "Reply only with one of the allowed categories, exactly as written.\n" + none_line + "\n"
        f"Allowed categories:\n{opts}\n\n"
        f'Complaint narrative:\n"""{text[: C.GEMINI_MAX_CHARS]}"""'
    )


def gemini_classify(client, text, candidates, seed_key=0, retries=6, allow_none=True):
    """One complaint per call (the method the web app uses).
    Returns (label, NONE_OPTION or None; latency_seconds; usage dict)."""
    cands = prepare_candidates(candidates, seed_key, allow_none)
    schema = {"type": "OBJECT",
              "properties": {"issue": {"type": "STRING", "enum": cands}},
              "required": ["issue"]}
    cfg = {"response_mime_type": "application/json", "response_schema": schema}
    delay = 5.0
    for attempt in range(retries):
        try:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=C.GEMINI_MODEL, contents=build_prompt(text, cands), config=cfg)
            dt = time.perf_counter() - t0
            usage = {}
            um = getattr(resp, "usage_metadata", None)
            if um is not None:
                usage = {"in": getattr(um, "prompt_token_count", None),
                         "out": getattr(um, "candidates_token_count", None)}
            try:
                ans = json.loads(resp.text).get("issue")
            except Exception:
                ans = None
            return (ans if ans in cands else None), dt, usage
        except Exception as e:   # 429 / 503: back off and retry
            msg = str(e)
            if attempt == retries - 1:
                print("  giving up:", msg[:120])
                return None, None, {"error": msg[:200]}
            print(f"  API error ({msg[:60]}...), retrying in {delay:.0f}s")
            time.sleep(delay)
            delay = min(delay * 2, 120)


def build_batch_prompt(items):
    """items: list of (item_no, text, candidates). Each complaint has its own allowed list."""
    parts = [
        "You classify U.S. consumer financial complaints submitted to the CFPB.",
        "For EACH numbered complaint below, choose the ONE issue category that best describes",
        "the consumer's main problem, using only that complaint's own allowed categories,",
        "copied exactly as written. Judge every complaint independently.",
        f'If a complaint\'s list contains "{C.NONE_OPTION}", choose it only when no listed issue fits.',
        'Return a JSON array with one object per complaint: {"id": <number>, "issue": "<category>"}.',
        ""]
    for no, text, cands in items:
        opts = "\n".join(f"  - {c}" for c in cands)
        parts.append(f"### Complaint {no}\nAllowed categories:\n{opts}\n"
                     f'Narrative:\n"""{text[: C.GEMINI_BATCH_MAX_CHARS]}"""\n')
    return "\n".join(parts)


def gemini_classify_batch(client, items, retries=6):
    """items: list of (key, text, candidates, allow_none). One API call classifies them all.
    Returns ({key: label, NONE_OPTION or None}, latency_seconds, usage) or (None, None, {"error": ...})."""
    prepared, back = [], {}
    for no, (key, text, cands, allow_none) in enumerate(items, start=1):
        c = prepare_candidates(cands, key, allow_none)
        prepared.append((no, text, c))
        back[no] = (key, set(c))
    schema = {"type": "ARRAY", "items": {"type": "OBJECT",
              "properties": {"id": {"type": "INTEGER"}, "issue": {"type": "STRING"}},
              "required": ["id", "issue"]}}
    cfg = {"response_mime_type": "application/json", "response_schema": schema}
    delay = 5.0
    for attempt in range(retries):
        try:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=C.GEMINI_MODEL, contents=build_batch_prompt(prepared), config=cfg)
            dt = time.perf_counter() - t0
            usage = {}
            um = getattr(resp, "usage_metadata", None)
            if um is not None:
                usage = {"in": getattr(um, "prompt_token_count", None),
                         "out": getattr(um, "candidates_token_count", None)}
            out = {key: None for key, _ in back.values()}
            try:
                for r in json.loads(resp.text):
                    no = int(r.get("id", -1))
                    if no in back and r.get("issue") in back[no][1]:
                        out[back[no][0]] = r["issue"]
            except Exception:
                pass
            return out, dt, usage
        except Exception as e:
            msg = str(e)
            if attempt == retries - 1 or "PerDay" in msg or "per day" in msg.lower():
                print("  giving up:", msg[:160])
                return None, None, {"error": msg[:300]}
            print(f"  API error ({msg[:60]}...), retrying in {delay:.0f}s")
            time.sleep(delay)
            delay = min(delay * 2, 120)


def load_cache(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                out[(r["split"], r["mode"], str(r["cid"]))] = r
    return out


def append_cache(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def gemini_summarize(client, text, issue, retries=2):
    """Short neutral case summary and one suggested next step for complaint staff.
    Returns (summary, next_action) or (None, None) on failure."""
    prompt = (
        "You help staff at a consumer financial complaint desk.\n"
        f"The complaint has been classified as: {issue}.\n"
        "Write (1) a neutral summary of the consumer's complaint in at most 2 sentences, and "
        "(2) one practical next step for the staff member handling it (for example, which records to check "
        "or which team to contact). Do not give legal advice and do not judge who is right.\n\n"
        f'Complaint narrative:\n"""{text[: C.GEMINI_MAX_CHARS]}"""')
    schema = {"type": "OBJECT", "properties": {"summary": {"type": "STRING"}, "next_action": {"type": "STRING"}},
              "required": ["summary", "next_action"]}
    for _ in range(retries):
        try:
            resp = client.models.generate_content(
                model=C.GEMINI_MODEL, contents=prompt,
                config={"response_mime_type": "application/json", "response_schema": schema})
            d = json.loads(resp.text)
            return d.get("summary"), d.get("next_action")
        except Exception as e:
            print("  summary failed:", str(e)[:120])
            time.sleep(3)
    return None, None
