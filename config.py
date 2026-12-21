"""Central configuration for the CSC649 encoder-LLM cascade project.
Edit values here, not inside the scripts, so every run is reproducible."""
import os

SEED = 42

# ---------- paths ----------
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")      # models, logits, probabilities
RES_DIR = os.path.join(ROOT, "results")      # tables, json summaries
FIG_DIR = os.path.join(ROOT, "figures")      # png figures for the report
CACHE_DIR = os.path.join(ROOT, "llm_cache")  # cached LLM answers (jsonl)
for _d in (DATA_DIR, OUT_DIR, RES_DIR, FIG_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------- data ----------
N_LABELS = 8                  # number of most frequent issues kept
MIN_CHARS = 50                # drop very short narratives
# The CFPB changed its product and issue options on 24 Aug 2023, so earlier complaints use an older
# label list. Training starts on that date so every split uses the same label list.
# Time-based split: validation and test are strictly later than training.
TRAIN_PERIOD = ("2023-08-24", "2024-12-31")
VAL_PERIOD = ("2025-01-01", "2025-06-30")
TEST_PERIOD = ("2025-07-01", "2025-12-31")
N_TRAIN, N_VAL, N_TEST = 18000, 3000, 4000   # about 25,000 in total
NEAR_DUP_THRESHOLD = 0.90     # MinHash Jaccard similarity for near-duplicates
# None = issues from all products. Set to e.g. "Credit reporting" to keep only products whose name
# contains that text (case is ignored).
PRODUCT_FILTER = None

# ---------- stage 1 encoders (both are fine-tuned and compared) ----------
# The encoder with the higher VALIDATION macro F1 becomes stage 1 of the cascade (chosen in s04).
ENCODERS = {
    "modernbert": {"hf": "answerdotai/ModernBERT-base", "batch": 16, "grad_accum": 1, "lr": 3e-5,
                   "fp16": True, "name": "ModernBERT-base"},
    # DeBERTa-v3 is slower and uses more memory on a T4: batch 8 x 2 steps = the same effective batch of 16.
    # If the training loss becomes nan, set "fp16": False.
    "deberta": {"hf": "microsoft/deberta-v3-base", "batch": 8, "grad_accum": 2, "lr": 3e-5,
                "fp16": True, "name": "DeBERTa-v3-base", "use_fast": False},
}
MAX_LEN = 512                 # lower to 384 if Colab runs out of memory (same value for both encoders)
EPOCHS = 3
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

# ---------- cascade ----------
TOP_K = 3                     # candidates given to the LLM
NONE_OPTION = "None of these"  # extra option: the LLM can say the right issue is not in the top-3
TAU_GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 ... 0.95
TAU_MAX = max(TAU_GRID)       # LLM answers are cached for every item below this
REVIEW_TAU = 0.40             # below this AND the LLM disagrees -> human review flag
REVIEW_TAU_GRID = [0.30, 0.35, 0.40, 0.45, 0.50]   # values compared in s06 (review rate vs errors caught)

# ---------- Gemini (cloud LLM) ----------
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MAX_CHARS = 4000       # narrative characters sent to the LLM (single call, web app)
LLM_ONLY_SUBSET = 500         # stratified test subset for the LLM-only reference
ABLATION_SUBSET = 300         # deferred validation items for top-3 vs all-labels
REQUEST_PAUSE_S = 4.5         # pause between calls (free tier: 15 requests per minute)
LLM_BATCH = 20                # complaints per API call in offline evaluation (free tier: 500 calls/day)
GEMINI_BATCH_MAX_CHARS = 2500 # narrative characters per complaint inside a batch
SINGLE_CHECK_N = 100          # deferred test items also sent one per call, to compare with batched answers
LLM_CACHE_FILE = "gemini_batch_cache_v2.jsonl"   # batched answers used by s06 (v2 = keyed by complaint id)
LLM_SINGLE_CACHE_FILE = "gemini_single_cache_v2.jsonl"  # one-per-call answers (same method as the web app)

# ---------- open LLM (runs on the Colab GPU, no API) ----------
OPEN_LLM_MODEL = os.environ.get("OPEN_LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
OPEN_LLM_FALLBACK = "Qwen/Qwen2.5-3B-Instruct"    # used if the first model cannot be loaded
OPEN_LLM_MAX_CHARS = 2500
OPEN_LLM_CACHE_FILE = "open_llm_cache_v2.jsonl"

# ---------- web app ----------
# Issue -> team routing (keyword rules, checked in order; the first match wins).
TEAM_RULES = [
    (("fraud", "identity", "unauthorized", "scam"), "Fraud & Identity Theft Team"),
    (("investigation", "dispute"), "Disputes & Investigations Team"),
    (("incorrect", "inaccurate", "wrong"), "Credit Report Accuracy Team"),
    (("improper use", "privacy", "without permission"), "Privacy & Data Use Team"),
    (("debt", "collect", "owed"), "Debt Collection Team"),
    (("account", "transaction", "payment", "card"), "Accounts & Payments Team"),
]
DEFAULT_TEAM = "General Complaints Team"
