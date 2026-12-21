# How to Run the Project, Step by Step

This guide takes you from the zip file to the final results and the web demo.
Read it once before you start. Times are for a free Google Colab T4 GPU.

---

## Part 0. What changed in this version (read first)

| Change | Why | Effect on you |
| --- | --- | --- |
| Training data now starts on **24 Aug 2023** | The CFPB changed its issue list on that date, so older complaints use a different label list | **The dataset must be rebuilt** (step 1), so every later step runs again |
| A second encoder, **DeBERTa-v3-base**, is trained and compared with ModernBERT | Sir asks for a comparison of different models and SOTA approaches | One more training run (about 3–5 h) |
| The better encoder on **validation** data becomes stage 1 | A fair, data-based choice (the test set is never used to choose) | Automatic in step 4 |
| The LLM may answer **"None of these"**, and such complaints go to **staff review** | A real stage 3 (human-in-the-loop) | New Gemini answers are needed |
| An **open LLM (Qwen)** runs on the Colab GPU as a second stage-2 option | Compares a cloud LLM with a free, private local LLM | About 1–2 h extra |
| New experiments: calibration ablation, review-rule analysis, batched vs one-per-call check | More evidence and critical thinking | Automatic in step 6 |
| Web app: consumer portal, complaint checklist, tracking code, status page, email, team routing | Shows practical value for the public and staff | Optional email and Telegram setup |
| Merged from the second version: staff sign-in, Telegram chatbot for consumers, Gemini case summary, rate limits, review pages | One complete system for the group | Optional `STAFF_PASSWORD` and bot setup |
| New analysis E12: merged label groups | Shows that most errors are between overlapping issues | Step 10, a few seconds, no GPU |

**How much time you need in total (Plan A):** about 1 day of GPU work spread over 2 days, plus 1–2 days for the
Gemini free quota. Start as early as possible.

**Short on time? (Plan B):** see Part 6 at the end.

---

## Part 1. Set up Google Drive and Colab (10 minutes)

1. Unzip `csc649_cascade_v3.zip` on your computer. You get a folder called `csc649_cascade`.
2. **If you have an old `csc649_cascade` folder in Google Drive**, rename it to `csc649_cascade_old`
   (keep it as a backup; do not delete it yet).
3. Upload the new `csc649_cascade` folder to **My Drive**, so the path is `MyDrive/csc649_cascade`.
4. Open `run_in_colab.ipynb` from Drive with **Google Colab**.
5. In Colab: **Runtime → Change runtime type → T4 GPU → Save**.
6. Run the first three cells: **Mount Drive**, **pip install**, **Check progress**.
   Every time you open a new Colab session, run these three cells first.

> Tip: run the cells one at a time, never "Run all". Each step saves its results in Drive, so you can close
> Colab and continue later from the first step that says `not yet`.

---

## Part 2. Build the data and the models

### Step 1 — Download the CFPB archive and build the dataset (15–30 min)
1. Run the **download** cell. It downloads 11 zip files from the CFPB into temporary Colab storage.
2. Run the **s01** cell. When it finishes, it prints the split sizes and the number of duplicates removed.
3. **Run s01 only once.** Running it again later would change the dataset and break the saved answers.

Check: `data/train.csv`, `data/val.csv`, `data/test.csv`, `data/labels.json` and `results/data_report.json` exist.

### Step 2 — Baseline (5 min)
Run the **s02** cell. It prints the TF-IDF + Logistic Regression results.

### Step 3a — Train ModernBERT (1.5–3 h)
Run `!python s03_train_encoder.py --model modernbert`.
- If Colab disconnects, just run the same cell again. It continues from the last saved epoch.
- If you see **CUDA out of memory**, open `config.py`, set `MAX_LEN = 384`, and run again
  (then use 384 for DeBERTa too, so the comparison stays fair).

### Step 3b — Train DeBERTa-v3 (3–5 h)
Run `!python s03_train_encoder.py --model deberta`.
- If the training loss shows `nan`, open `config.py` and change `"fp16": True` to `"fp16": False`
  for `deberta`, then run again (slower, but stable).
- Tip: you can train DeBERTa on a second day.

### Step 4 — Calibrate and choose the stage-1 encoder (1 min)
Run the **s04** cell. It prints a table of both encoders and the line `Stage 1 encoder: ...`.
The choice is saved in `results/encoder_choice.json`. Every later step uses this encoder automatically.

---

## Part 3. Run the LLM steps

### Step 5 — Gemini answers (about 1–2 days because of the free quota)
1. Get a free API key at **https://aistudio.google.com/apikey**.
2. In Colab, click the **key icon** (Secrets) on the left. Add a secret named `GEMINI_API_KEY` with your key.
   Turn on **Notebook access**.
3. Run the first Step 5 cell. It runs `--test_model` (one request) and `--dry_run`.
   - If the test says **"OK - the key and model work"**, continue.
   - If not, the model name may not be on your free tier. In the cell, remove the `#` in front of
     `os.environ['GEMINI_MODEL'] = ...` and put a model name that AI Studio lists for you (a Flash or Flash-Lite model).
     **Do not change the model halfway through**: all answers must come from one model.
4. Run the cache cell `!python s05_llm_cache.py --max_calls 480`.
5. When it says **"Quota reached"**, stop. Run the same cell again after the daily reset
   (about 3–4 pm Malaysia time).
6. Repeat until the dry run shows `remaining: 0` and `remaining_single: 0`.

### Step 6 — Evaluation (1 min, no API calls)
Run the **s06** cell. It creates every table in `results/` and every figure in `figures/`.
It prints `Open-LLM comparison skipped` the first time — that is normal; step 7 adds it.

### Step 7 — Open LLM (1–2 h) and evaluate again
Run the step 7 cell. It loads **Qwen3-4B-Instruct** on the GPU (or Qwen2.5-3B if the first cannot load),
answers the same complaints, and then runs **s06** again to add the comparison tables.
If Colab disconnects, run it again; it continues where it stopped.

---

## Part 4. The web system

### Step 8 — Load the test-period complaints into the dashboard (5 min)
Run the **download** cell from Step 1 again if this is a new session (not s01), then run the **s08** cell.

### Step 9 — Latency (10 min)
Run the **s07** cell. It measures how long the full system takes per complaint on a CPU.
It needs your Gemini key (Step 5 cell) to include LLM-reviewed requests.

### Step 10 — Merged label groups (a few seconds, no GPU, no API)
Run the **s09** cell. It rescores the saved predictions with the overlapping issues merged into 5 groups and
writes `results/table_merged_labels.csv`.

### Step 11 — Download the results
Run the last cell. Download **`results_for_report.zip`** (for the report) and **`web_app_data.zip`**
(for the demo) from the Drive folder.

### Run the web app on your laptop
1. Install **Python 3.10 or newer** (https://www.python.org/downloads/; on Windows tick *Add Python to PATH*).
2. Copy the project folder to your laptop. Unzip `web_app_data.zip` **inside** the project folder, so these exist:
   `app/complaints.db`, `outputs/<encoder>-final/`, `data/labels.json`, `results/calibration.json`,
   `results/summary.json`, `results/encoder_choice.json`.
3. Open a terminal in the project folder and run:
   ```bash
   pip install -r requirements.txt
   ```
4. Set your keys (optional; skip any you do not have).

   **Windows PowerShell**
   ```powershell
   $env:GEMINI_API_KEY="your_key"
   $env:TELEGRAM_BOT_TOKEN="123:abc"; $env:TELEGRAM_CHAT_ID="123456"
   $env:SMTP_HOST="smtp.gmail.com"; $env:SMTP_PORT="587"; $env:SMTP_USER="you@gmail.com"; $env:SMTP_PASS="app_password"
   ```
   **macOS / Linux**
   ```bash
   export GEMINI_API_KEY=your_key
   export TELEGRAM_BOT_TOKEN=123:abc TELEGRAM_CHAT_ID=123456
   export SMTP_HOST=smtp.gmail.com SMTP_PORT=587 SMTP_USER=you@gmail.com SMTP_PASS=app_password
   ```
   **Before you share a public link**, also set a staff password (then visitors only see the consumer pages):
   ```powershell
   $env:STAFF_PASSWORD="choose_a_password"; $env:FLASK_SECRET="any_long_random_text"
   ```
   For the **Telegram chatbot**, also set the bot's username (without @), e.g.
   `$env:TELEGRAM_BOT_USERNAME="cfpb5c02_bot"`. The chatbot starts by itself when `TELEGRAM_BOT_TOKEN` is set.
5. Start the app: `python app/app.py`, then open **http://127.0.0.1:5000**.

Without a Gemini key, the app still works and keeps the encoder's label (the page says the LLM is off).

**Telegram setup (free, 5 min):** in Telegram, talk to **@BotFather** → `/newbot` → copy the token. Send any
message to your new bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and copy the
number after `"chat":{"id":`. That number is the **staff alert chat** (`TELEGRAM_CHAT_ID`). Consumers just open
`t.me/<bot username>` and send their complaint; they get a tracking code and an update when staff review it.
Only **one** copy of the app may run with the same bot token (the laptop **or** Hugging Face, not both).

**Gmail setup for email (5 min):** turn on 2-step verification in your Google account, then create an
**App password** (Google Account → Security → App passwords) and use it as `SMTP_PASS`.
Use a group email account, not a personal one.

### Demo script for the video (about 2–3 minutes)
1. **Submit complaint** page: paste a complaint with missing details → **Check my complaint** → show the
   checklist (and the AI tip) → add the missing detail → **Submit** → show the tracking code and team.
2. **Check status**: enter the tracking code → show the progress steps.
   **Telegram chatbot** (on a teammate's phone): send a complaint to the bot → show the tracking code reply → `/status`.
3. **Classify** (staff): paste an unclear complaint (one that mixes two issues) → show the confidence,
   "Reviewed by Gemini" and the review flag.
4. **Review queue** (after **Staff sign in**): open the flagged complaint → read the reason → **Generate with
   Gemini** for the case summary → correct the label → show the email or Telegram update arriving on the phone.
5. **Dashboard**: show the trend chart, a spike alert, workload by team and the state map.
6. **API** page: run the `curl` example in a terminal to show another system using the API.

---

## Part 6. Plan B — if you do not have time to rerun everything

Use this only if the deadline is too close. It keeps your **old dataset** and old ModernBERT model.

1. In `config.py`, change `TRAIN_PERIOD` back to `("2023-01-01", "2024-12-31")`.
2. Copy your old `data/`, `outputs/` and `llm_cache/` folders into the new project folder. **Do not run s01.**
3. Run `!python tools/convert_old_cache.py` (it reuses your old Gemini answers).
4. Run step 3b (DeBERTa) and step 4.
   - If step 4 chooses **ModernBERT**, the old Gemini answers can be reused: run step 5 (only the missing
     answers are requested), then steps 6–11.
   - If step 4 chooses **DeBERTa**, the top-3 candidates change, so step 5 asks Gemini again for most items.
5. In the report, say clearly: (a) training starts in January 2023, before the CFPB changed its issue list
   (a limitation), and (b) the old Gemini answers had no "None of these" option, so stage 3 is triggered only
   by low-confidence disagreement and invalid answers.

---

## Part 7. Problems and fixes

| Problem | Fix |
| --- | --- |
| `CUDA out of memory` | `MAX_LEN = 384` in `config.py` (same for both encoders), run the training cell again |
| DeBERTa loss is `nan` | `"fp16": False` for `deberta` in `config.py` |
| `No encoder logits found` | Run step 3 first |
| `Some deferred val items have no LLM answer` | Step 5 is not finished — run it again until `remaining: 0` |
| `Quota reached` | Wait for the daily reset and run the cell again |
| Gemini test gives no valid answer | Change `GEMINI_MODEL` (see step 5) **before** collecting answers |
| Open LLM cannot load | The script tries Qwen2.5-3B automatically; or set `OPEN_LLM_MODEL` to another small instruct model |
| Dashboard map is empty | Run the download cell, then step 8 again |
| Web app: `FileNotFoundError ... -final` | `web_app_data.zip` was not unzipped inside the project folder |
| Email not sent | Check the App password and `SMTP_*` values; the app still works without email |
| Telegram `409 Conflict` | The same bot runs somewhere else (laptop and Hugging Face). Stop one, or set `TELEGRAM_POLLING=0` on it |
| Cannot open staff pages | `STAFF_PASSWORD` is set: click **Staff sign in** and use that password |

---

## Part 8. Which file goes into which part of the report

| Report section | Files |
| --- | --- |
| 3.1 Dataset (Table 3.1, Appendix A1) | `results/data_report.json`, `results/table_label_counts.csv` |
| 5.2 E1 main results | `results/table_main_results_test.csv` |
| 5.3 E2 encoder comparison | `results/table_encoder_comparison.csv` |
| 5.4 E3 calibration | `results/calibration.json`, `figures/fig_reliability.png` |
| 5.5 E4 threshold sweep | `results/table_threshold_sweep_val.csv`, `figures/fig_threshold_curve.png`, `results/table_cascade_stats_test.csv` |
| 5.6 Significance | `results/summary.json` (`mcnemar`, `bootstrap_macro_f1_gain_95ci`) |
| 5.7 Per-class and errors | `results/table_per_class_f1_test.csv`, `figures/fig_confusion_*.png`, `summary.json` (`top_confusions_stage1`) |
| 5.8 E5 top-3 vs all labels | `results/table_ablation_val.csv` |
| 5.9 E9 calibration ablation | `results/table_calibration_ablation_test.csv`, `results/table_calibration_matched_calls_test.csv` |
| 5.10 E10 review rule | `results/table_review_rule_test.csv` |
| 5.11 E6 and E11 LLM comparison | `results/table_llm_only_subset_test.csv`, `results/table_llm_comparison_test.csv`, `figures/fig_quality_vs_llm_use.png` |
| 5.13 E12 merged label groups | `results/table_merged_labels.csv`, `results/table_merged_labels_per_group.csv` |
| 5.12 E7 and E8 efficiency | `results/latency_cpu.json`, `summary.json` (`llm_calls`, `single_vs_batch`), `results/table_single_vs_batch.csv` |

When you have the results, send `results_for_report.zip` to Claude to fill in every [●] in the report.
