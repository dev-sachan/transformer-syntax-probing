"""
src/attention/runner.py

Phase 2 main script.

For each language + model combination:
  1. Load the dev split sentences (from Phase 1 parser)
  2. Extract word-level attention matrices (n_layers × n_heads per sentence)
  3. Immediately compute structural metrics per head
  4. Save results to results/attention_{model}_{lang}.json

We use the DEV split (not train) for attention extraction because:
  - Faster (1,000-2,000 sentences is enough for reliable UAS estimates)
  - Standard practice in probing literature (Clark et al. 2019 used dev)
  - Avoids any overlap with training data for probing classifiers in Phase 4

Usage:
    python src/attention/runner.py --model bert --lang en
    python src/attention/runner.py --model gpt2 --lang en
    python src/attention/runner.py --model bert --lang all
    python src/attention/runner.py --model all  --lang all
"""

import os, sys, json, argparse
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import LANGUAGES, MODELS, RESULTS_DIR, DEVICE
from src.baseline.parser  import load_ud_sentences
from src.baseline.metrics import all_metrics, sentence_to_digraph
from src.attention.extractor import AttentionExtractor


# ── Model → language mapping ──────────────────────────────────────────────────
# bert-base-uncased is English only.
# bert-base-multilingual-cased (mBERT) handles all other languages.
# gpt2 is English only — for other languages we skip or note limitation.

MODEL_LANG_MAP = {
    "bert": {
        "en": MODELS["bert"],
        "hi": MODELS["mbert"],
        "cs": MODELS["mbert"],
        "de": MODELS["mbert"],
        "la": MODELS["mbert"],
        "ru": MODELS["mbert"],
        "sa": MODELS["mbert"],
        "es": MODELS["mbert"],
        "ur": MODELS["mbert"],
    },
    "gpt2": {
        "en": MODELS["gpt2"],
        # GPT-2 is English only — other languages skipped with a note
    },
}

# How many dev sentences to process per language (more = slower but more reliable)
MAX_DEV_SENTS = 1000


# ── Per-head metric computation ───────────────────────────────────────────────

def compute_head_metrics(attn_matrix: np.ndarray, tokens: list) -> dict:
    import networkx as nx

    n = len(tokens)
    if n == 0:
        return {}

    mat = attn_matrix.copy()
    np.fill_diagonal(mat, 0.0)

    predicted_heads = np.argmax(mat, axis=1)

    pred_arcs = {}
    for dep_0idx, head_0idx in enumerate(predicted_heads):
        dep_1  = dep_0idx + 1
        head_1 = head_0idx + 1
        if head_1 == dep_1:
            head_1 = 0
        pred_arcs[dep_1] = head_1

    # UAS vs gold
    gold_arcs = {tok["id"]: tok["head"] for tok in tokens}
    correct = sum(1 for dep, head in pred_arcs.items()
                  if gold_arcs.get(dep) == head)
    uas = correct / n if n > 0 else 0.0

    # Build graph
    G = nx.DiGraph()
    G.add_node(0)
    for dep_1 in range(1, n + 1):
        G.add_node(dep_1)
    for dep_1, head_1 in pred_arcs.items():
        G.add_edge(head_1, dep_1)

    # Tree depth — only valid if graph is a DAG (no cycles)
    try:
        depth = nx.dag_longest_path_length(G)
    except nx.NetworkXUnfeasible:
        depth = -1  # cycle detected — mark as invalid

    # Graph density
    ne = G.number_of_edges()
    nn = G.number_of_nodes()
    density = ne / (nn * (nn - 1)) if nn > 1 else 0.0

    # Max arity
    degrees = [G.out_degree(node) for node in G.nodes() if node != 0]
    max_ar = max(degrees) if degrees else 0
    branching = [d for d in degrees if d > 0]
    mean_ar = sum(branching) / len(branching) if branching else 0.0

    # Dep distance
    fake_tokens = [{"id": d, "head": pred_arcs[d], "form": "", "deprel": ""}
                   for d in range(1, n + 1)]
    distances = [abs(t["head"] - t["id"]) for t in fake_tokens if t["head"] != 0]
    dep_dist = sum(distances) / len(distances) if distances else 0.0

    return {
        "uas":           uas,
        "tree_depth":    depth,
        "max_arity":     max_ar,
        "mean_arity":    mean_ar,
        "dep_distance":  dep_dist,
        "graph_density": density,
    }

# ── Main extraction function ──────────────────────────────────────────────────

def run_extraction(model_key: str, lang: str):
    """
    Extract attention + compute per-head metrics for one model × language pair.
    Saves to results/attention_{model_key}_{lang}.json
    """
    if lang not in MODEL_LANG_MAP.get(model_key, {}):
        print(f"\n  [Phase 2] Skipping {model_key} × {lang} "
              f"(GPT-2 is English-only)")
        return

    model_name = MODEL_LANG_MAP[model_key][lang]
    lang_name  = LANGUAGES[lang]["name"]
    dev_path   = LANGUAGES[lang]["dev"]

    print(f"\n{'='*60}")
    print(f"  Model    : {model_name}")
    print(f"  Language : {lang_name} ({lang})")
    print(f"  Dev file : {dev_path}")
    print(f"{'='*60}\n")

    # ── Load dev sentences ────────────────────────────────────────────────
    all_sents = list(load_ud_sentences(dev_path))
    # Cap at MAX_DEV_SENTS for speed
    if len(all_sents) > MAX_DEV_SENTS:
        import random
        random.seed(42)
        sents = random.sample(all_sents, MAX_DEV_SENTS)
        print(f"  Sampled {MAX_DEV_SENTS} sentences from {len(all_sents)} in dev split")
    else:
        sents = all_sents
        print(f"  Using all {len(sents)} dev sentences")

    # ── Load model ────────────────────────────────────────────────────────
    extractor = AttentionExtractor(model_name, device=DEVICE)
    n_layers  = extractor.n_layers
    n_heads   = extractor.n_heads

    # ── Per-head accumulators ─────────────────────────────────────────────
    # For each (layer, head): collect UAS and structural metrics over all sentences
    head_metrics = {}
    for l in range(n_layers):
        for h in range(n_heads):
            head_metrics[(l, h)] = {
                "uas":          [],
                "tree_depth":   [],
                "max_arity":    [],
                "mean_arity":   [],
                "dep_distance": [],
                "graph_density":[],
            }

    processed = 0

    # ── Main extraction loop ──────────────────────────────────────────────
    for sent_idx, tokens, attn in extractor.extract(sents, desc=f"  {lang_name}"):
        # attn shape: (n_layers, n_heads, n_words, n_words)
        n_words = len(tokens)

        for l in range(n_layers):
            for h in range(n_heads):
                head_attn = attn[l, h]  # (n_words, n_words)
                m = compute_head_metrics(head_attn, tokens)
                if not m:
                    continue
                for key, val in m.items():
                    head_metrics[(l, h)][key].append(val)

        processed += 1

    print(f"\n  Processed {processed} sentences successfully")

    # ── Aggregate: mean over all sentences per head ───────────────────────
    results = {
        "model":      model_name,
        "model_key":  model_key,
        "language":   lang,
        "lang_name":  lang_name,
        "n_sentences":processed,
        "n_layers":   n_layers,
        "n_heads":    n_heads,
        "heads": {}
    }

    # Also compute averaged-head baseline (mean over all 144 matrices)
    avg_uas    = []
    avg_depth  = []
    avg_arity  = []
    avg_dist   = []
    avg_density= []

    for l in range(n_layers):
        for h in range(n_heads):
            key   = f"{l}_{h}"
            stats = head_metrics[(l, h)]
            if not stats["uas"]:
                continue

            mean_uas   = float(np.mean(stats["uas"]))
            valid_depths = [d for d in stats["tree_depth"] if d >= 0]
            mean_depth = float(np.mean(valid_depths)) if valid_depths else -1.0
            mean_arity = float(np.mean(stats["max_arity"]))
            mean_dist  = float(np.mean(stats["dep_distance"]))
            mean_dens  = float(np.mean(stats["graph_density"]))

            results["heads"][key] = {
                "layer":        l,
                "head":         h,
                "uas":          mean_uas,
                "tree_depth":   mean_depth,
                "max_arity":    mean_arity,
                "mean_arity":   float(np.mean(stats["mean_arity"])),
                "dep_distance": mean_dist,
                "graph_density":mean_dens,
            }

            avg_uas.append(mean_uas)
            avg_depth.append(mean_depth)
            avg_arity.append(mean_arity)
            avg_dist.append(mean_dist)
            avg_density.append(mean_dens)

    # Best head by UAS
    best_key = max(results["heads"], key=lambda k: results["heads"][k]["uas"])
    best     = results["heads"][best_key]

    results["summary"] = {
        "best_head":       best_key,
        "best_uas":        best["uas"],
        "mean_uas_all_heads": float(np.mean(avg_uas)),
        "mean_depth_all_heads": float(np.mean(avg_depth)),
        "mean_arity_all_heads": float(np.mean(avg_arity)),
        "mean_dist_all_heads":  float(np.mean(avg_dist)),
    }

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"attention_{model_key}_{lang}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n  Saved → {out_path}")
    print(f"\n  ┌─ Summary: {model_name} × {lang_name} ───────────────────")
    print(f"  │  Best head (UAS)  : layer={best['layer']}  head={best['head']}  "
          f"UAS={best['uas']:.3f}")
    print(f"  │  Mean UAS all heads : {results['summary']['mean_uas_all_heads']:.3f}")
    print(f"  │  Mean depth all     : {results['summary']['mean_depth_all_heads']:.2f}")
    print(f"  │  Mean arity all     : {results['summary']['mean_arity_all_heads']:.2f}")
    print(f"  └{'─'*52}")

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 — attention extraction")
    parser.add_argument("--model", default="bert",
                        choices=["bert", "gpt2", "all"],
                        help="Model to use (default: bert)")
    parser.add_argument("--lang",  default="en",
                        choices=list(LANGUAGES.keys()) + ["all"],
                        help="Language (default: en)")
    args = parser.parse_args()

    models = ["bert", "gpt2"] if args.model == "all" else [args.model]
    langs  = list(LANGUAGES.keys()) if args.lang == "all" else [args.lang]

    for model_key in models:
        for lang in langs:
            run_extraction(model_key, lang)

    print("\n  Phase 2 complete. Results saved to results/")
