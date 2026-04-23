"""
LM1 — Central config. Edit paths here, nowhere else.
"""

import os

# ── Root ─────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(ROOT, "data", "ud")
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

# ── Languages ────────────────────────────────────────────
# Czech  → run concat command first to create cs_pdtc-ud-train.conllu
# Russian → run concat command first to create ru_syntagrus-ud-train.conllu
LANGUAGES = {
    "en": {
        "name":  "English",
        "train": os.path.join(DATA_DIR, "en",       "en_ewt-ud-train.conllu"),
        "dev":   os.path.join(DATA_DIR, "en",       "en_ewt-ud-dev.conllu"),
    },
    "hi": {
        "name":  "Hindi",
        "train": os.path.join(DATA_DIR, "hi",       "hi_hdtb-ud-train.conllu"),
        "dev":   os.path.join(DATA_DIR, "hi",       "hi_hdtb-ud-dev.conllu"),
    },
    "cs": {
        "name":  "Czech",
        "train": os.path.join(DATA_DIR, "czech",    "cs_pdtc-ud-train.conllu"),   # concatenated
        "dev":   os.path.join(DATA_DIR, "czech",    "cs_pdtc-ud-dev.conllu"),
    },
    "de": {
        "name":  "German",
        "train": os.path.join(DATA_DIR, "german",   "de_gsd-ud-train.conllu"),
        "dev":   os.path.join(DATA_DIR, "german",   "de_gsd-ud-dev.conllu"),
    },
    "la": {
        "name":  "Latin",
        "train": os.path.join(DATA_DIR, "latin",    "la_llct-ud-train.conllu"),
        "dev":   os.path.join(DATA_DIR, "latin",    "la_llct-ud-dev.conllu"),
    },
    "ru": {
        "name":  "Russian",
        "train": os.path.join(DATA_DIR, "russian",  "ru_syntagrus-ud-train.conllu"),  # concatenated
        "dev":   os.path.join(DATA_DIR, "russian",  "ru_syntagrus-ud-dev.conllu"),
    },
    "sa": {
        "name":  "Sanskrit",
        "train": os.path.join(DATA_DIR, "sanskrit", "sa_vedic-ud-train.conllu"),
        "dev":   os.path.join(DATA_DIR, "sanskrit", "sa_vedic-ud-dev.conllu"),
    },
    "es": {
        "name":  "Spanish",
        "train": os.path.join(DATA_DIR, "spanish",  "es_gsd-ud-train.conllu"),
        "dev":   os.path.join(DATA_DIR, "spanish",  "es_gsd-ud-dev.conllu"),
    },
    "ur": {
        "name":  "Urdu",
        "train": os.path.join(DATA_DIR, "urdu",     "ur_udtb-ud-train.conllu"),
        "dev":   os.path.join(DATA_DIR, "urdu",     "ur_udtb-ud-dev.conllu"),
    },
}

# ── Sentence length filter ───────────────────────────────
MIN_SENT_LEN = 5
MAX_SENT_LEN = 30

# ── Models (Phase 2 onwards) ─────────────────────────────
MODELS = {
    "bert":  "bert-base-uncased",
    "mbert": "bert-base-multilingual-cased",
    "gpt2":  "gpt2",
}
BATCH_SIZE = 8
DEVICE     = "cuda"