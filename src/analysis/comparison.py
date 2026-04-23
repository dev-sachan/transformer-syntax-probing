"""
src/analysis/comparison.py

Phase 5 — The Core Comparison.

Answers the research question:
  "Do syntactically specialized attention heads produce dependency trees
   that are more structurally similar to human UD trees?"

Compares 4 conditions for each model × language:
  1. Gold UD trees (human baseline — from Phase 1)
  2. All-head average attention (null condition)
  3. Top-K syntactic heads (from Phase 4 probing)
  4. Best single head by UAS (from Phase 3)

Metrics compared (all from Phase 1 baseline):
  - tree_depth, max_arity, dep_distance, graph_density

Statistical tests:
  - KS test (distribution similarity to gold)
  - Cohen's d (effect size of gap from gold)

Usage:
    python src/analysis/comparison.py --model bert --lang en
    python src/analysis/comparison.py --model bert --lang all
"""

import os, sys, json, argparse
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import LANGUAGES, MODELS, RESULTS_DIR, DEVICE
from src.baseline.parser     import load_ud_sentences
from src.attention.extractor import AttentionExtractor
from src.attention.runner    import MODEL_LANG_MAP, MAX_DEV_SENTS
from src.trees.mst           import mst_tree
from src.trees.uas           import uas_score

import random
import networkx as nx


# ── Metric computation from arcs ──────────────────────────────────────────────

def arcs_to_metrics(arcs: dict, n: int) -> dict:
    G = nx.DiGraph()
    G.add_node(0)
    for i in range(1, n + 1):
        G.add_node(i)
    for dep, head in arcs.items():
        G.add_edge(head, dep)

    try:
        depth = nx.dag_longest_path_length(G)
    except nx.NetworkXUnfeasible:
        depth = -1

    degrees = [G.out_degree(v) for v in G.nodes() if v != 0]
    max_ar  = max(degrees) if degrees else 0
    branching = [d for d in degrees if d > 0]
    mean_ar = sum(branching) / len(branching) if branching else 0.0

    distances = [abs(arcs.get(d, 0) - d) for d in range(1, n+1)
                 if arcs.get(d, 0) != 0]
    dep_dist = sum(distances) / len(distances) if distances else 0.0

    ne   = G.number_of_edges()
    nn   = G.number_of_nodes()
    dens = ne / (nn * (nn - 1)) if nn > 1 else 0.0

    return {
        "tree_depth":    depth,
        "max_arity":     max_ar,
        "mean_arity":    mean_ar,
        "dep_distance":  dep_dist,
        "graph_density": dens,
    }


# ── Statistical tests ──────────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Effect size between two distributions."""
    pooled_std = np.sqrt((np.std(a)**2 + np.std(b)**2) / 2)
    if pooled_std == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def ks_distance(a: np.ndarray, b: np.ndarray) -> dict:
    """KS test — how similar are two distributions?"""
    stat, pval = stats.ks_2samp(a, b)
    return {"ks_stat": float(stat), "p_value": float(pval)}


# ── Main Phase 5 function ──────────────────────────────────────────────────────

def run_comparison(model_key: str, lang: str, top_k_values=(5, 10, 20)):
    """
    Run the full Phase 5 comparison for one model × language.
    """
    if lang not in MODEL_LANG_MAP.get(model_key, {}):
        print(f"\n  [Phase 5] Skipping {model_key} × {lang}")
        return

    model_name = MODEL_LANG_MAP[model_key][lang]
    lang_name  = LANGUAGES[lang]["name"]
    dev_path   = LANGUAGES[lang]["dev"]

    print(f"\n{'='*60}")
    print(f"  Phase 5 — Core Comparison")
    print(f"  Model    : {model_name}")
    print(f"  Language : {lang_name} ({lang})")
    print(f"{'='*60}\n")

    # ── Load Phase 1 baseline arrays ──────────────────────────────────────
    baseline_path = os.path.join(RESULTS_DIR, f"baseline_{lang}.json")
    if not os.path.exists(baseline_path):
        print(f"  ERROR: Missing {baseline_path} — run Phase 1 first")
        return
    with open(baseline_path) as f:
        baseline = json.load(f)

    gold_arrays = {k: np.array(baseline["arrays"][k])
                   for k in ["tree_depth","max_arity","dep_distance","graph_density"]}
    gold_means  = {k: baseline["metrics"][k]["mean"] for k in gold_arrays}

    # ── Load Phase 4 probing results for top-K head lists ─────────────────
    probing_path = os.path.join(RESULTS_DIR, f"probing_{model_key}_{lang}.json")
    if not os.path.exists(probing_path):
        print(f"  ERROR: Missing {probing_path} — run Phase 4 first")
        return
    with open(probing_path) as f:
        probing = json.load(f)

    top_k_head_lists = {}
    for k in top_k_values:
        key = f"top_{k}"
        if key in probing["top_k_heads"]:
            top_k_head_lists[k] = [
                (entry["layer"], entry["head"])
                for entry in probing["top_k_heads"][key]
            ]

    # ── Load sentences ────────────────────────────────────────────────────
    all_sents = list(load_ud_sentences(dev_path))
    if len(all_sents) > MAX_DEV_SENTS:
        random.seed(42)
        sents = random.sample(all_sents, MAX_DEV_SENTS)
    else:
        sents = all_sents
    print(f"  Sentences: {len(sents)}")

    # ── Load model ────────────────────────────────────────────────────────
    extractor = AttentionExtractor(model_name, device=DEVICE)
    n_layers  = extractor.n_layers
    n_heads   = extractor.n_heads

    # ── Condition accumulators ────────────────────────────────────────────
    METRIC_KEYS = ["tree_depth","max_arity","dep_distance","graph_density"]
    def empty_acc():
        return {k: [] for k in METRIC_KEYS + ["uas"]}

    cond_all_avg = empty_acc()   # Condition 2: average all heads
    cond_best    = empty_acc()   # Condition 4: best single head by UAS
    cond_topk    = {k: empty_acc() for k in top_k_values}  # Condition 3

    # Find best head from Phase 3 results
    trees_path = os.path.join(RESULTS_DIR, f"trees_{model_key}_{lang}.json")
    best_layer, best_head = 0, 0
    if os.path.exists(trees_path):
        with open(trees_path) as f:
            trees_data = json.load(f)
        bkey = trees_data["summary"]["best_head_key"]
        best_layer = trees_data["heads"][bkey]["layer"]
        best_head  = trees_data["heads"][bkey]["head"]
        print(f"  Best head (Phase 3): L{best_layer} H{best_head}")

    # ── Main extraction loop ──────────────────────────────────────────────
    from tqdm import tqdm
    for sent_idx, tokens, attn in extractor.extract(sents, desc="  Comparing"):
        n = len(tokens)

        # Condition 2 — average all heads
        avg_attn = attn.mean(axis=(0, 1))
        avg_arcs = mst_tree(avg_attn)
        m = arcs_to_metrics(avg_arcs, n)
        for k in METRIC_KEYS:
            cond_all_avg[k].append(m[k])
        cond_all_avg["uas"].append(uas_score(avg_arcs, tokens))

        # Condition 4 — best single head
        best_attn = attn[best_layer, best_head]
        best_arcs = mst_tree(best_attn)
        m = arcs_to_metrics(best_arcs, n)
        for k in METRIC_KEYS:
            cond_best[k].append(m[k])
        cond_best["uas"].append(uas_score(best_arcs, tokens))

        # Condition 3 — top-K syntactic heads
        for k_val in top_k_values:
            if k_val not in top_k_head_lists:
                continue
            heads_list = top_k_head_lists[k_val]
            # Average attention across top-K heads
            topk_matrices = [attn[l, h] for l, h in heads_list]
            topk_avg = np.mean(topk_matrices, axis=0)
            topk_arcs = mst_tree(topk_avg)
            m = arcs_to_metrics(topk_arcs, n)
            for metric in METRIC_KEYS:
                cond_topk[k_val][metric].append(m[metric])
            cond_topk[k_val]["uas"].append(uas_score(topk_arcs, tokens))

    # ── Aggregate and compare ─────────────────────────────────────────────
    def agg(lst):
        valid = [v for v in lst if v >= 0]
        return {"mean": float(np.mean(valid)) if valid else -1.0,
                "std":  float(np.std(valid))  if valid else 0.0,
                "arr":  valid}

    def compare_to_gold(arr, gold_arr, metric):
        arr_np  = np.array(arr)
        gold_np = np.array(gold_arr)
        ks      = ks_distance(arr_np, gold_np)
        d       = cohens_d(arr_np, gold_np)
        gap     = float(np.mean(arr_np)) - float(np.mean(gold_np))
        return {"ks_stat": ks["ks_stat"], "p_value": ks["p_value"],
                "cohens_d": d, "mean_gap": gap,
                "ai_mean": float(np.mean(arr_np)),
                "gold_mean": float(np.mean(gold_np))}

    # Build results dict
    results = {
        "model": model_name, "model_key": model_key,
        "language": lang,    "lang_name": lang_name,
        "n_sentences": len(sents),
        "gold_means": gold_means,
        "conditions": {}
    }

    # Condition 2
    c2 = {"name": "all_heads_avg", "label": "All-head average"}
    for metric in METRIC_KEYS:
        a = agg(cond_all_avg[metric])
        c2[metric] = {**a, **compare_to_gold(a["arr"], gold_arrays[metric], metric)}
    c2["uas"] = agg(cond_all_avg["uas"])
    results["conditions"]["all_heads_avg"] = c2

    # Condition 4
    c4 = {"name": "best_head", "label": f"Best head (L{best_layer} H{best_head})"}
    for metric in METRIC_KEYS:
        a = agg(cond_best[metric])
        c4[metric] = {**a, **compare_to_gold(a["arr"], gold_arrays[metric], metric)}
    c4["uas"] = agg(cond_best["uas"])
    results["conditions"]["best_head"] = c4

    # Condition 3 — top-K
    for k_val in top_k_values:
        if k_val not in cond_topk:
            continue
        ck = {"name": f"top_{k_val}", "label": f"Top-{k_val} syntactic heads"}
        for metric in METRIC_KEYS:
            a = agg(cond_topk[k_val][metric])
            ck[metric] = {**a, **compare_to_gold(a["arr"], gold_arrays[metric], metric)}
        ck["uas"] = agg(cond_topk[k_val]["uas"])
        results["conditions"][f"top_{k_val}"] = ck

    # ── Print summary table ───────────────────────────────────────────────
    print(f"\n  Results for {lang_name} ({model_name})")
    print(f"\n  {'Condition':<25} {'Depth':>7} {'Arity':>7} {'Dist':>7} {'UAS':>7} {'KS(depth)':>10}")
    print(f"  {'─'*65}")
    print(f"  {'Gold UD (human)':<25} "
          f"{gold_means['tree_depth']:>7.2f} "
          f"{gold_means['max_arity']:>7.2f} "
          f"{gold_means['dep_distance']:>7.2f} "
          f"{'—':>7} {'0.000':>10}")

    for cname, cdata in results["conditions"].items():
        d = cdata.get("tree_depth", {})
        a = cdata.get("max_arity",  {})
        dist = cdata.get("dep_distance", {})
        uas_ = cdata.get("uas", {})
        ks   = d.get("ks_stat", 0)
        print(f"  {cdata['label']:<25} "
              f"{d.get('mean',-1):>7.2f} "
              f"{a.get('mean',-1):>7.2f} "
              f"{dist.get('mean',-1):>7.2f} "
              f"{uas_.get('mean',-1):>7.3f} "
              f"{ks:>10.3f}")

    # ── The key question: does top-K narrow the gap? ──────────────────────
    print(f"\n  ┌─ Key finding: does top-K narrow the gap to human trees? ─")
    all_ks   = results["conditions"]["all_heads_avg"]["tree_depth"]["ks_stat"]
    best_ks  = results["conditions"]["best_head"]["tree_depth"]["ks_stat"]
    for k_val in top_k_values:
        if f"top_{k_val}" in results["conditions"]:
            topk_ks = results["conditions"][f"top_{k_val}"]["tree_depth"]["ks_stat"]
            improvement = (all_ks - topk_ks) / all_ks * 100 if all_ks > 0 else 0
            direction   = "CLOSER ✓" if topk_ks < all_ks else "FURTHER ✗"
            print(f"  │  Top-{k_val:<3} KS={topk_ks:.3f}  vs all-heads KS={all_ks:.3f}  "
                  f"→ {direction}  ({improvement:+.1f}%)")
    print(f"  └{'─'*58}")

    # ── Save ──────────────────────────────────────────────────────────────
    # Remove raw arrays from output (too large)
    for cname in results["conditions"]:
        for metric in METRIC_KEYS:
            if metric in results["conditions"][cname]:
                results["conditions"][cname][metric].pop("arr", None)

    out_path = os.path.join(RESULTS_DIR, f"comparison_{model_key}_{lang}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved → {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5 — Core comparison")
    parser.add_argument("--model", default="bert", choices=["bert","gpt2","all"])
    parser.add_argument("--lang",  default="en",
                        choices=list(LANGUAGES.keys()) + ["all"])
    args = parser.parse_args()

    models = ["bert","gpt2"] if args.model == "all" else [args.model]
    langs  = list(LANGUAGES.keys()) if args.lang == "all" else [args.lang]

    for model_key in models:
        for lang in langs:
            run_comparison(model_key, lang)

    print("\n  Phase 5 complete.")
