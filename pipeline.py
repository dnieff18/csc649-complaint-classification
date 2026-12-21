"""Inference pipeline used by the Flask app and the latency benchmark (the same cascade as s06)."""
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config as C
from common import clean_text, gemini_classify, make_client, softmax, stage1_key, team_for


class CascadePipeline:
    def __init__(self, device=None):
        self.key = stage1_key()
        self.encoder_name = C.ENCODERS[self.key]["name"]
        mdir = os.path.join(C.OUT_DIR, f"{self.key}-final")
        if not os.path.exists(os.path.join(mdir, "config.json")) and os.environ.get("MODEL_REPO"):
            # hosted demo (e.g. Hugging Face Spaces): download the fine-tuned model from a model repository
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=os.environ["MODEL_REPO"], local_dir=mdir, token=os.environ.get("HF_TOKEN"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(mdir)
        self.model = AutoModelForSequenceClassification.from_pretrained(mdir).to(self.device).eval()
        self.labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
        self.T = json.load(open(os.path.join(C.RES_DIR, "calibration.json")))["temperature"]
        summ = os.path.join(C.RES_DIR, "summary.json")
        self.tau = json.load(open(summ))["tau_star"] if os.path.exists(summ) else 0.6
        try:
            self.client = make_client()
        except Exception as e:      # app still works without a key (encoder only)
            print("Gemini disabled:", e)
            self.client = None

    @torch.no_grad()
    def predict(self, raw_text):
        t0 = time.perf_counter()
        text = clean_text(raw_text)
        enc = self.tok(text, truncation=True, max_length=C.MAX_LEN, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits.float().cpu().numpy()
        p = softmax(logits, self.T)[0]
        order = np.argsort(-p)
        top = [(self.labels[i], float(p[i])) for i in order[: C.TOP_K]]
        t_bert = time.perf_counter() - t0
        final, conf = top[0][0], top[0][1]
        res = {"bert_label": final, "confidence": conf, "top3": top, "llm_reviewed": False, "llm_called": False,
               "llm_label": None, "llm_status": "not needed", "review_flag": False, "review_reason": "",
               "tau": self.tau, "bert_s": t_bert, "encoder": self.encoder_name}
        if conf < self.tau:
            if self.client is None:
                res["llm_status"] = "LLM unavailable - encoder label kept"
            else:
                ans, _, _ = gemini_classify(self.client, text, [l for l, _ in top], seed_key=0, retries=2)
                res["llm_called"] = True
                res["llm_reviewed"] = ans is not None
                if ans is None:
                    res["llm_status"] = "no valid answer - sent to staff"
                    res["review_flag"], res["review_reason"] = True, "llm_invalid"
                elif ans == C.NONE_OPTION:
                    res["llm_label"], res["llm_status"] = ans, "none of the top-3 fits - sent to staff"
                    res["review_flag"], res["review_reason"] = True, "llm_none"
                else:
                    res["llm_label"], res["llm_status"] = ans, "answered"
                    if ans != final and conf < C.REVIEW_TAU:
                        res["review_flag"], res["review_reason"] = True, "disagree_low_conf"
                    final = ans
        res["final_label"] = final
        res["team"] = team_for(final)
        res["total_s"] = time.perf_counter() - t0
        return res
