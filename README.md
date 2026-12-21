# Consumer Financial Complaint Issue Classification using a Confidence-Based ModernBERT–LLM Cascade

CSC649 Special Topics · Group 5C-02 · Ainun Najwa, Nasrin Auni, Nur Dinie Fatinah · Lecturer: Ts. Dr. Zaaba Ahmad

A fine-tuned encoder (the better of **ModernBERT-base** and **DeBERTa-v3-base** on validation data) classifies every
CFPB complaint narrative into one of 8 issue categories. When its temperature-calibrated confidence is below a
threshold τ (chosen on validation data), an LLM (**Gemini**, or an **open Qwen model** on the GPU) picks the issue from
the encoder's top-3 candidates or answers "None of these". Complaints the LLM cannot settle go to a **staff review
queue**. A Flask web system serves consumers (complaint helper, tracking code, email updates, **Telegram chatbot**) and
staff behind a password sign-in (review queue with **Gemini case summary**, team routing, Telegram alerts, trend
dashboard, state map, REST API).

**Step-by-step instructions: [`HOW_TO_RUN.md`](HOW_TO_RUN.md).**

## Project structure

| File | Purpose |
| --- | --- |
| `config.py` | All settings (periods, sizes, encoders, τ grid, LLM models, team routing) |
| `common.py` | Text cleaning, metrics, ECE, 3-stage cascade logic, Gemini calls, team routing |
| `s01_prepare_data.py` | Narratives from 24 Aug 2023 to Dec 2025, top-8 issues, exact + MinHash dedup, time split |
| `s02_baseline_tfidf.py` | TF-IDF (1–2 grams) + Logistic Regression baseline |
| `s03_train_encoder.py` | Fine-tune ModernBERT-base or DeBERTa-v3-base (`--model`) with class-weighted loss |
| `s04_calibrate.py` | Temperature scaling per encoder; choose the stage-1 encoder on validation macro F1 |
| `s05_llm_cache.py` | Cached, resumable Gemini calls (cascade, LLM-only reference, ablation, one-per-call check) |
| `s05b_open_llm.py` | Open LLM (Qwen) as stage 2 on the Colab GPU, option scoring, cached |
| `s06_evaluate.py` | Experiments E1–E11: tables, figures, McNemar test, bootstrap CI |
| `s07_latency.py` | End-to-end latency (mean, p50, p95) of the deployed pipeline |
| `s08_dashboard_data.py` | Loads the classified test set (with US state) into the web app database |
| `s09_merged_labels.py` | E12: scores the saved predictions again with the overlapping issues merged into 5 groups |
| `pipeline.py` | Inference pipeline shared by the app and the latency benchmark |
| `app/` | Flask web system (`app.py` pages and API, `service.py` shared actions, `telegram_bot.py` public chatbot) |
| `tools/convert_old_cache.py` | Plan B only: reuse Gemini answers from the old version |
| `run_in_colab.ipynb` | Runs every step in Google Colab |

## Main results (test set: 4,000 complaints, July–December 2025)

| Model | Accuracy | Macro F1 | Sent to LLM |
| --- | --- | --- | --- |
| TF-IDF + Logistic Regression | 0.570 | 0.597 | 0% |
| ModernBERT-base (stage 1, chosen on validation) | 0.557 | 0.607 | 0% |
| DeBERTa-v3-base | 0.535 | 0.591 | 0% |
| **Cascade, τ* = 0.55 (Gemini as stage 2)** | **0.600** | **0.621** | 52.1% |
| Cascade, τ* = 0.55 (Qwen3-4B as stage 2) | 0.591 | 0.595 | 52.1% |
| Cascade + staff review of 8.4% (upper bound) | 0.644 | 0.668 | 52.1% |

Gemini fixed 427 and broke 254 complaints (net +173, McNemar p < 0.001). A cost-aware threshold of 0.45 gives the
same macro F1 (0.622) with only 27.4% of complaints sent to the LLM. When the three credit-report issues and the two
debt issues are merged, accuracy rises from 0.557 to 0.907 (E12): most errors are between overlapping issues. All tables are in `results/`, all figures in `figures/`.

## Experiments

| ID | Experiment | Output |
| --- | --- | --- |
| E1 | TF-IDF baseline vs encoders vs cascade | `table_main_results_test.csv` |
| E2 | ModernBERT vs DeBERTa-v3 (stage-1 choice) | `table_encoder_comparison.csv` |
| E3 | Calibration (ECE, reliability diagram) | `calibration.json`, `fig_reliability.png` |
| E4 | Threshold sweep on validation | `table_threshold_sweep_val.csv`, `fig_threshold_curve.png` |
| E5 | Ablation: top-3 vs all labels for the LLM | `table_ablation_val.csv` |
| E6 | Cascade vs LLM-only (Gemini and open LLM) | `table_llm_only_subset_test.csv` |
| E7 | Efficiency (tokens, latency) | `summary.json`, `latency_cpu.json` |
| E8 | Batched vs one-per-call Gemini answers | `table_single_vs_batch.csv` |
| E9 | Ablation: with vs without calibration | `table_calibration_ablation_test.csv` |
| E10 | Stage 3 human-review rule | `table_review_rule_test.csv` |
| E11 | Gemini vs open LLM as stage 2 | `table_llm_comparison_test.csv` |
| E12 | Merged label groups (where the errors are) | `table_merged_labels.csv` |

## Web system features

| Feature | Where | Who benefits |
| --- | --- | --- |
| Complaint helper checklist (+ optional AI tip) and submission | `/` | Consumers |
| Tracking code, status page, email receipt and review update | `/status` | Consumers |
| Telegram chatbot: send a complaint, get a tracking code, `/status`, update after review | Telegram | Consumers who prefer messaging |
| Staff sign-in (public visitors see only the consumer pages) and rate limits | `/login` | Staff, system owner |
| Classify a complaint with full model details and team | `/staff` | Complaint desk staff |
| Human review queue with the reason, pages, confirm or correct | `/review` | Supervisors |
| Gemini case summary and suggested next step | `/review/<id>` | Supervisors |
| Team routing by issue | everywhere | Teams |
| Telegram alerts (flagged complaints, spikes) | staff chat | Staff on duty |
| Weekly trends, spike alerts, workload by team, state map with top issue | `/dashboard` | Managers, regulators |
| REST API and corrections export for retraining | `/api-docs` | Other systems, model maintainers |

Optional environment variables: `GEMINI_API_KEY`, `GEMINI_MODEL`, `STAFF_PASSWORD`, `FLASK_SECRET`,
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_BOT_USERNAME`, `PUBLIC_BASE_URL`,
`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM`, `API_KEY`, `OPEN_LLM_MODEL`.

## Data

CFPB Consumer Complaint Database: https://www.consumerfinance.gov/data-research/consumer-complaints/
Narratives come from the CFPB FOIA narratives archive (the live database stopped publishing narratives on
14 Aug 2026). Only public, CFPB-scrubbed narratives are used. Raw data is not committed to this repository.

## Reproducibility

Seed 42 everywhere. The `results/` and `figures/` folders hold the outputs of the run reported in the final report. LLM answers are cached by Complaint ID in `llm_cache/`, so `s06_evaluate.py` rebuilds every
table without new API calls. The exact model ID is stored with each cached answer.
