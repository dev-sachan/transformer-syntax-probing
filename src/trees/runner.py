"""
src/trees/runner.py

Phase 3 — MST tree construction and comparison.

Re-processes the same sentences as Phase 2 using the MST algorithm.
For each attention head:
  - Builds a valid tree using Chu-Liu/Edmonds MST
  - Computes UAS vs gold UD tree
  - Computes structural metrics (depth, arity, dep distance, density)
  - Compares both methods (argmax vs MST)

Saves to results/trees_{model}_{lang}.json

Usage:
    python src/trees/runner.py --model bert --lang en
    python src/trees/runner.py --model bert --lang all
    python src/trees/runner.py --model all  --lang all
"""

import os, sys, json, argparse, random
import numpy as np
from tqdm import tqdm
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import LANGUAGES, MODELS, RESULTS_DIR, DEVICE
from src.baseline.parser  import load_ud_sentences
from src.baseline.metrics import (
    tree_depth, max_arity, mean_arity,
    dependency_distance, graph_density, sentence_to_digraph
)
from src.attention.extractor import AttentionExtractor
from src.attention.runner    import MODEL_LANG_MAP, MAX_DEV_SENTS
from src.trees.mst           import mst_tree, validate_tree
from src.trees.argmax        import argmax_tree
from src.trees.uas           import uas_score


# ── Build graph from arcs ─────────────────────────────────────────────────────

def arcs_to_digraph(arcs: dict, n: int) -> nx.DiGraph:
    """Convert arc dict {dep → head} to NetworkX DiGraph."""
    G = nx.DiGraph()
    G.add_node(0)  # virtual ROOT
    for i in range(1, n + 1):
        G.add_node(i)
    for dep, head in arcs.items():
        G.add_edge(head, dep)
    return G


def compute_tree_metrics(arcs: dict, tokens: list) -> dict:
    """Compute all structural metrics for a set of predicted arcs."""
    n = len(tokens)
    G = arcs_to_digraph(arcs, n)

    # Tree depth — safe version
    try:
        depth = nx.dag_longest_path_length(G)
    except nx.NetworkXUnfeasible:
        depth = -1  # cycle — shouldn't happen with MST

    # Arity
    degrees   = [G.out_degree(node) for node in G.nodes() if node != 0]
    max_ar    = max(degrees) if degrees else 0
    branching = [d for d in degrees if d > 0]
    mean_ar   = sum(branching) / len(branching) if branching else 0.0

    # Dep distance
    distances = [abs(arcs.get(dep, 0) - dep)
                 for dep in range(1, n + 1)
                 if arcs.get(dep, 0) != 0]
    dep_dist  = sum(distances) / len(distances) if distances else 0.0

    # Graph density
    ne   = G.number_of_edges()
    nn   = G.number_of_nodes()
    dens = ne / (nn * (nn - 1)) if nn > 1 else 0.0

    # Root count (should be 1 for valid trees)
    roots = sum(1 for dep, head in arcs.items() if head == 0)

    return {
        "tree_depth":    depth,
        "max_arity":     max_ar,
        "mean_arity":    mean_ar,
        "dep_distance":  dep_dist,
        "graph_density": dens,
        "root_count":    roots,
    }


# ── Main Phase 3 function ─────────────────────────────────────────────────────

def run_phase3(model_key: str, lang: str):
    """
    Run MST tree construction for one model × language pair.
    Also re-runs argmax for direct comparison.
    """
    if lang not in MODEL_LANG_MAP.get(model_key, {}):
        print(f"\n  [Phase 3] Skipping {model_key} × {lang} (GPT-2 is English-only)")
        return

    model_name = MODEL_LANG_MAP[model_key][lang]
    lang_name  = LANGUAGES[lang]["name"]
    dev_path   = LANGUAGES[lang]["dev"]

    print(f"\n{'='*60}")
    print(f"  Phase 3 — MST Tree Construction")
    print(f"  Model    : {model_name}")
    print(f"  Language : {lang_name} ({lang})")
    print(f"{'='*60}\n")

    # ── Load same dev sentences as Phase 2 ───────────────────────────────
    all_sents = list(load_ud_sentences(dev_path))
    if len(all_sents) > MAX_DEV_SENTS:
        random.seed(42)  # same seed as Phase 2 → same sample
        sents = random.sample(all_sents, MAX_DEV_SENTS)
        print(f"  Using same {MAX_DEV_SENTS} sentences as Phase 2 (seed=42)")
    else:
        sents = all_sents
        print(f"  Using all {len(sents)} dev sentences")

    # ── Load model ────────────────────────────────────────────────────────
    extractor = AttentionExtractor(model_name, device=DEVICE)
    n_layers  = extractor.n_layers
    n_heads   = extractor.n_heads

    # ── Per-head accumulators ─────────────────────────────────────────────
    def empty_acc():
        return {
            "uas_mst":     [], "uas_argmax":   [],
            "tree_depth":  [], "max_arity":    [],
            "mean_arity":  [], "dep_distance": [],
            "graph_density": [], "root_count": [],
        }

    mst_acc    = {(l, h): empty_acc() for l in range(n_layers) for h in range(n_heads)}
    # Also accumulate for average-head baseline
    avg_acc    = empty_acc()
    processed  = 0

    # ── Main loop ─────────────────────────────────────────────────────────
    for sent_idx, tokens, attn in extractor.extract(
            sents, desc=f"  {lang_name} MST"):
        # attn: (n_layers, n_heads, n_words, n_words)
        n_words = len(tokens)

        # Average-head baseline: mean all 144 matrices
        avg_attn = attn.mean(axis=(0, 1))  # (n_words, n_words)
        avg_arcs = mst_tree(avg_attn)
        am = compute_tree_metrics(avg_arcs, tokens)
        avg_acc["uas_mst"].append(uas_score(avg_arcs, tokens))
        for k in ["tree_depth", "max_arity", "mean_arity",
                  "dep_distance", "graph_density", "root_count"]:
            avg_acc[k].append(am[k])

        for l in range(n_layers):
            for h in range(n_heads):
                head_attn = attn[l, h]  # (n_words, n_words)

                # MST tree
                mst_arcs  = mst_tree(head_attn)
                mm = compute_tree_metrics(mst_arcs, tokens)
                mst_acc[(l, h)]["uas_mst"].append(uas_score(mst_arcs, tokens))
                for k in ["tree_depth", "max_arity", "mean_arity",
                          "dep_distance", "graph_density", "root_count"]:
                    mst_acc[(l, h)][k].append(mm[k])

                # Argmax UAS (for comparison — same as Phase 2)
                ax_arcs = argmax_tree(head_attn)
                mst_acc[(l, h)]["uas_argmax"].append(
                    uas_score(ax_arcs, tokens))

        processed += 1

    print(f"\n  Processed {processed} sentences")

    # ── Aggregate ─────────────────────────────────────────────────────────
    def agg(acc_list):
        valid = [v for v in acc_list if v >= 0]
        return float(np.mean(valid)) if valid else -1.0

    results = {
        "model":       model_name,
        "model_key":   model_key,
        "language":    lang,
        "lang_name":   lang_name,
        "n_sentences": processed,
        "n_layers":    n_layers,
        "n_heads":     n_heads,
        "avg_head_baseline": {
            "uas_mst":      agg(avg_acc["uas_mst"]),
            "tree_depth":   agg(avg_acc["tree_depth"]),
            "max_arity":    agg(avg_acc["max_arity"]),
            "mean_arity":   agg(avg_acc["mean_arity"]),
            "dep_distance": agg(avg_acc["dep_distance"]),
            "graph_density":agg(avg_acc["graph_density"]),
        },
        "heads": {}
    }

    best_mst_uas = -1
    best_mst_key = None

    for l in range(n_layers):
        for h in range(n_heads):
            key = f"{l}_{h}"
            acc = mst_acc[(l, h)]
            if not acc["uas_mst"]:
                continue

            entry = {
                "layer":          l,
                "head":           h,
                "uas_mst":        agg(acc["uas_mst"]),
                "uas_argmax":     agg(acc["uas_argmax"]),
                "tree_depth":     agg(acc["tree_depth"]),
                "max_arity":      agg(acc["max_arity"]),
                "mean_arity":     agg(acc["mean_arity"]),
                "dep_distance":   agg(acc["dep_distance"]),
                "graph_density":  agg(acc["graph_density"]),
                "root_count_mean":agg(acc["root_count"]),
            }
            results["heads"][key] = entry

            if entry["uas_mst"] > best_mst_uas:
                best_mst_uas = entry["uas_mst"]
                best_mst_key = key

    # Summary
    all_mst_uas   = [v["uas_mst"]    for v in results["heads"].values()]
    all_mst_depth = [v["tree_depth"] for v in results["heads"].values() if v["tree_depth"] >= 0]
    all_mst_arity = [v["max_arity"]  for v in results["heads"].values()]

    best = results["heads"][best_mst_key]
    results["summary"] = {
        "best_head_key":    best_mst_key,
        "best_uas_mst":     best["uas_mst"],
        "best_layer":       best["layer"],
        "best_head":        best["head"],
        "mean_uas_mst_all": float(np.mean(all_mst_uas)),
        "mean_depth_mst":   float(np.mean(all_mst_depth)) if all_mst_depth else -1.0,
        "mean_arity_mst":   float(np.mean(all_mst_arity)),
    }

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"trees_{model_key}_{lang}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n  Saved → {out_path}")
    print(f"\n  ┌─ Phase 3 Summary: {model_name} × {lang_name} ─────────────")
    print(f"  │  Best head (MST UAS) : L{best['layer']} H{best['head']}  "
          f"UAS={best['uas_mst']:.3f}")
    print(f"  │  Mean UAS (MST, all) : {results['summary']['mean_uas_mst_all']:.3f}")
    print(f"  │  Mean depth (MST)    : {results['summary']['mean_depth_mst']:.2f}  "
          f"← now valid (no more -1)")
    print(f"  │  Mean arity (MST)    : {results['summary']['mean_arity_mst']:.2f}")
    print(f"  │  Avg-head UAS        : {results['avg_head_baseline']['uas_mst']:.3f}")
    print(f"  └{'─'*56}")

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3 — MST tree construction")
    parser.add_argument("--model", default="bert",
                        choices=["bert", "gpt2", "all"])
    parser.add_argument("--lang",  default="en",
                        choices=list(LANGUAGES.keys()) + ["all"])
    args = parser.parse_args()

    models = ["bert", "gpt2"] if args.model == "all" else [args.model]
    langs  = list(LANGUAGES.keys()) if args.lang == "all" else [args.lang]

    for model_key in models:
        for lang in langs:
            run_phase3(model_key, lang)

    print("\n  Phase 3 complete.")
