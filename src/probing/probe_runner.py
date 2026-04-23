"""
src/probing/probe_runner.py

Trains one logistic regression probe per attention head.
Ranks all 144 heads by probe accuracy.

For each (layer, head):
  - Build dataset: features from attention weights, labels = deprel
  - Train logistic regression (80/20 split)
  - Record accuracy + macro-F1

Then:
  - Rank all heads by accuracy
  - Select top-K syntactic heads
  - Save results to results/probing_{model}_{lang}.json

Usage:
    python src/probing/probe_runner.py --model bert --lang en
    python src/probing/probe_runner.py --model bert --lang all
"""

import os, sys, json, argparse
import numpy as np
from tqdm import tqdm
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import LANGUAGES, MODELS, RESULTS_DIR, DEVICE
from src.baseline.parser      import load_ud_sentences
from src.attention.extractor  import AttentionExtractor
from src.attention.runner     import MODEL_LANG_MAP, MAX_DEV_SENTS
from src.probing.features     import extract_features_for_head

import random
from sklearn.linear_model       import LogisticRegression
from sklearn.model_selection    import train_test_split
from sklearn.metrics            import accuracy_score, f1_score
from sklearn.preprocessing      import LabelEncoder
import joblib


# ── Train a single probe ───────────────────────────────────────────────────────

def train_probe(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Train a logistic regression probe on (X, y).

    Returns dict with accuracy, macro_f1, and per-class F1.
    """
    if len(X) < 20:
        return {"accuracy": 0.0, "macro_f1": 0.0, "n_examples": len(X)}

    # Encode string labels to integers
    le   = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = list(le.classes_)

    # 80/20 train/test split (stratified when possible)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, random_state=42)

    # Logistic regression — fast, interpretable, standard for probing
    clf = LogisticRegression(
        C=0.1,                      # regularisation
        class_weight="balanced",    # handle imbalanced deprel classes
        max_iter=1000,
        solver="lbfgs",
    
        random_state=42,
    )

    try:
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc    = float(accuracy_score(y_test, y_pred))
        f1     = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    except Exception:
        acc, f1 = 0.0, 0.0

    return {
        "accuracy":   acc,
        "macro_f1":   f1,
        "n_examples": len(X),
        "n_classes":  len(classes),
    }


# ── Main probing function ──────────────────────────────────────────────────────

def run_probing(model_key: str, lang: str, top_k_values=(5, 10, 20)):
    """
    Run probing for one model × language.
    Trains 144 probes (one per head), ranks them, saves results.
    """
    if lang not in MODEL_LANG_MAP.get(model_key, {}):
        print(f"\n  [Phase 4] Skipping {model_key} × {lang}")
        return

    model_name = MODEL_LANG_MAP[model_key][lang]
    lang_name  = LANGUAGES[lang]["name"]
    dev_path   = LANGUAGES[lang]["dev"]

    print(f"\n{'='*60}")
    print(f"  Phase 4 — Probing Classifiers")
    print(f"  Model    : {model_name}")
    print(f"  Language : {lang_name} ({lang})")
    print(f"{'='*60}\n")

    # ── Load sentences ────────────────────────────────────────────────────
    all_sents = list(load_ud_sentences(dev_path))
    if len(all_sents) > MAX_DEV_SENTS:
        random.seed(42)
        sents = random.sample(all_sents, MAX_DEV_SENTS)
        print(f"  Using same {MAX_DEV_SENTS} sentences (seed=42)")
    else:
        sents = all_sents

    # ── Load model ────────────────────────────────────────────────────────
    extractor = AttentionExtractor(model_name, device=DEVICE)
    n_layers  = extractor.n_layers
    n_heads   = extractor.n_heads
    n_total   = n_layers * n_heads

    print(f"\n  Extracting attention + building probe datasets...")
    print(f"  (This step collects features for all 144 heads at once)\n")

    # ── Collect features for all heads simultaneously ─────────────────────
    # We process sentence by sentence and accumulate per-head feature lists
    # Shape per head: list of (X_sent, y_sent) tuples
    head_X = {(l, h): [] for l in range(n_layers) for h in range(n_heads)}
    head_y = {(l, h): [] for l in range(n_layers) for h in range(n_heads)}

    for sent_idx, tokens, attn in extractor.extract(
            sents, desc="  Collecting features"):
        # attn: (n_layers, n_heads, n_words, n_words)
        for l in range(n_layers):
            for h in range(n_heads):
                X, y = extract_features_for_head(attn[l, h], tokens)
                if len(X) > 0:
                    head_X[(l, h)].append(X)
                    head_y[(l, h)].append(y)

    # ── Train probes in parallel using joblib ─────────────────────────────
    print(f"\n  Training {n_total} probes (one per head)...")

    def train_one_head(l, h):
        X_list = head_X[(l, h)]
        y_list = head_y[(l, h)]
        if not X_list:
            return (l, h, {"accuracy": 0.0, "macro_f1": 0.0, "n_examples": 0})
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        result = train_probe(X, y)
        return (l, h, result)

    jobs    = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    results_raw = joblib.Parallel(n_jobs=-1, verbose=0)(
        joblib.delayed(train_one_head)(l, h)
        for l, h in tqdm(jobs, desc="  Training probes", unit="head")
    )

    # ── Assemble results ──────────────────────────────────────────────────
    head_results = {}
    for l, h, res in results_raw:
        key = f"{l}_{h}"
        head_results[key] = {
            "layer":      l,
            "head":       h,
            "accuracy":   res["accuracy"],
            "macro_f1":   res["macro_f1"],
            "n_examples": res.get("n_examples", 0),
        }

    # ── Rank heads by accuracy ────────────────────────────────────────────
    ranked = sorted(head_results.items(),
                    key=lambda x: x[1]["accuracy"], reverse=True)

    print(f"\n  Top 10 heads by probe accuracy:")
    print(f"  {'Rank':<5} {'Layer':>5} {'Head':>5} {'Accuracy':>9} {'Macro-F1':>9}")
    print(f"  {'-'*40}")
    for rank, (key, info) in enumerate(ranked[:10], 1):
        print(f"  {rank:<5} {info['layer']:>5} {info['head']:>5} "
              f"{info['accuracy']:>9.3f} {info['macro_f1']:>9.3f}")

    # ── Top-K head lists ──────────────────────────────────────────────────
    top_k_heads = {}
    for k in top_k_values:
        top_k_heads[f"top_{k}"] = [
            {"key": key, "layer": info["layer"], "head": info["head"],
             "accuracy": info["accuracy"], "macro_f1": info["macro_f1"]}
            for key, info in ranked[:k]
        ]

    # ── Layer-level summary (which layers are most syntactic?) ────────────
    layer_accs = {}
    for l in range(n_layers):
        accs = [head_results[f"{l}_{h}"]["accuracy"] for h in range(n_heads)]
        layer_accs[l] = {
            "mean_accuracy": float(np.mean(accs)),
            "max_accuracy":  float(np.max(accs)),
            "best_head":     int(np.argmax(accs)),
        }

    # ── Assemble final output ─────────────────────────────────────────────
    output = {
        "model":      model_name,
        "model_key":  model_key,
        "language":   lang,
        "lang_name":  lang_name,
        "n_sentences":len(sents),
        "n_layers":   n_layers,
        "n_heads":    n_heads,
        "heads":      head_results,
        "ranked_heads": [
            {"rank": i+1, "key": k, "layer": v["layer"],
             "head": v["head"], "accuracy": v["accuracy"],
             "macro_f1": v["macro_f1"]}
            for i, (k, v) in enumerate(ranked)
        ],
        "top_k_heads":  top_k_heads,
        "layer_summary": layer_accs,
        "summary": {
            "best_head_key":     ranked[0][0],
            "best_head_layer":   ranked[0][1]["layer"],
            "best_head_idx":     ranked[0][1]["head"],
            "best_accuracy":     ranked[0][1]["accuracy"],
            "best_macro_f1":     ranked[0][1]["macro_f1"],
            "mean_accuracy_all": float(np.mean([v["accuracy"]
                                                for v in head_results.values()])),
            "random_baseline":   1.0 / max(
                len(set(np.concatenate([
                    y for ys in head_y.values() for y in ys
                ]) if any(head_y.values()) else ["x"])), 1),
        }
    }

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"probing_{model_key}_{lang}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)

    print(f"\n  Saved → {out_path}")
    print(f"\n  ┌─ Phase 4 Summary: {model_name} × {lang_name} ────────────")
    print(f"  │  Best head     : L{output['summary']['best_head_layer']} "
          f"H{output['summary']['best_head_idx']}  "
          f"acc={output['summary']['best_accuracy']:.3f}  "
          f"F1={output['summary']['best_macro_f1']:.3f}")
    print(f"  │  Mean acc all  : {output['summary']['mean_accuracy_all']:.3f}")

    # Print layer pattern
    print(f"  │  Layer pattern (mean acc per layer):")
    for l in range(n_layers):
        bar_len = int(layer_accs[l]["mean_accuracy"] * 40)
        bar = "█" * bar_len
        print(f"  │    L{l:>2}  {bar:<40}  "
              f"{layer_accs[l]['mean_accuracy']:.3f}  "
              f"(best H{layer_accs[l]['best_head']}={layer_accs[l]['max_accuracy']:.3f})")
    print(f"  └{'─'*58}")

    return output


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4 — Probing classifiers")
    parser.add_argument("--model", default="bert",
                        choices=["bert", "gpt2", "all"])
    parser.add_argument("--lang",  default="en",
                        choices=list(LANGUAGES.keys()) + ["all"])
    args = parser.parse_args()

    models = ["bert", "gpt2"] if args.model == "all" else [args.model]
    langs  = list(LANGUAGES.keys()) if args.lang == "all" else [args.lang]

    for model_key in models:
        for lang in langs:
            run_probing(model_key, lang)

    print("\n  Phase 4 complete.")
