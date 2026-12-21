"""Step 3 - fine-tune one stage-1 encoder (Colab T4 GPU). Run it once per encoder:
    python s03_train_encoder.py --model modernbert
    python s03_train_encoder.py --model deberta
Saves the model and the validation/test logits that every later step reuses (no retraining needed).
If the Colab session disconnects, run the same command again: training resumes from the last epoch."""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                          TrainingArguments, set_seed)

import config as C
from common import basic_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="modernbert", choices=list(C.ENCODERS))
KEY = ap.parse_args().model
E = C.ENCODERS[KEY]
print(f"Training {E['name']} ({E['hf']})")
set_seed(C.SEED)
labels = json.load(open(os.path.join(C.DATA_DIR, "labels.json")))
lab2id = {l: i for i, l in enumerate(labels)}
splits = {s: pd.read_csv(os.path.join(C.DATA_DIR, f"{s}.csv")) for s in ("train", "val", "test")}

tok = AutoTokenizer.from_pretrained(E["hf"], use_fast=E.get("use_fast", True))


def to_ds(df):
    ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": df["label"].map(lab2id).tolist()})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=C.MAX_LEN),
                  batched=True, remove_columns=["text"])


ds = {s: to_ds(d) for s, d in splits.items()}

# share of narratives longer than MAX_LEN tokens (they are truncated), measured with the real tokenizer
trunc = {}
for s, d in splits.items():
    n_tok = [len(x) for x in tok(d["text"].tolist(), truncation=False)["input_ids"]]
    trunc[s] = {"share_truncated": float(np.mean(np.array(n_tok) > C.MAX_LEN)),
                "median_tokens": int(np.median(n_tok))}
print("Truncation:", trunc)

# class weights = inverse frequency, normalised to mean 1
counts = np.bincount(ds["train"]["labels"], minlength=len(labels))
w = counts.sum() / (len(labels) * np.maximum(counts, 1))
class_w = torch.tensor(w, dtype=torch.float)


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        y = inputs.pop("labels")
        out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(out.logits, y, weight=class_w.to(out.logits.device))
        return (loss, out) if return_outputs else loss


def compute_metrics(p):
    return basic_metrics(p.label_ids, p.predictions.argmax(-1))


model = AutoModelForSequenceClassification.from_pretrained(
    E["hf"], num_labels=len(labels),
    id2label=dict(enumerate(labels)), label2id=lab2id)

args = TrainingArguments(
    output_dir=os.path.join(C.OUT_DIR, f"{KEY}-ckpt"),
    learning_rate=E["lr"], per_device_train_batch_size=E["batch"], gradient_accumulation_steps=E["grad_accum"],
    per_device_eval_batch_size=32, num_train_epochs=C.EPOCHS,
    warmup_steps=int(len(ds["train"]) / (E["batch"] * E["grad_accum"]) * C.EPOCHS * C.WARMUP_RATIO),
    weight_decay=C.WEIGHT_DECAY,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
    fp16=bool(E["fp16"]) and torch.cuda.is_available(), logging_steps=100, disable_tqdm=True, report_to="none", seed=C.SEED)

trainer = WeightedTrainer(model=model, args=args, train_dataset=ds["train"],
                          eval_dataset=ds["val"], processing_class=tok,
                          data_collator=DataCollatorWithPadding(tok),
                          compute_metrics=compute_metrics,
                          callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
t0 = time.perf_counter()
# resume automatically if an earlier Colab session saved a checkpoint (one per epoch)
_ckpts = glob.glob(os.path.join(C.OUT_DIR, f"{KEY}-ckpt", "checkpoint-*"))
print("Resuming from", max(_ckpts, key=os.path.getmtime) if _ckpts else "scratch")
trainer.train(resume_from_checkpoint=bool(_ckpts))
train_time = time.perf_counter() - t0

final_dir = os.path.join(C.OUT_DIR, f"{KEY}-final")
trainer.save_model(final_dir)
tok.save_pretrained(final_dir)

n_params = sum(p.numel() for p in model.parameters())
res = {"encoder": KEY, "hf_model": E["hf"], "n_params": n_params, "train_time_s": train_time,
       "truncation": trunc, "epoch_log": trainer.state.log_history}
for s in ("val", "test"):
    t1 = time.perf_counter()
    pred = trainer.predict(ds[s])
    res[f"{s}_infer_ms_per_doc"] = (time.perf_counter() - t1) / len(ds[s]) * 1000
    np.save(os.path.join(C.OUT_DIR, f"{KEY}_logits_{s}.npy"), pred.predictions)
    res[f"{s}_metrics"] = basic_metrics(pred.label_ids, pred.predictions.argmax(-1))
json.dump(res, open(os.path.join(C.RES_DIR, f"{KEY}_train.json"), "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "epoch_log"}, indent=2, default=float))
