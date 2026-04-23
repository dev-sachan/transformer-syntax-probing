"""
src/baseline/runner.py

Batch-processes all sentences in a language's treebank.
For each sentence: parses it → computes all metrics → stores results.
At the end: aggregates mean/std and saves to results/baseline_{lang}.json

Usage:
    python src/baseline/runner.py --lang en
    python src/baseline/runner.py --lang hi
    python src/baseline/runner.py --lang all   # runs both
"""

import os, sys, json, argparse, random
import numpy as np
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import LANGUAGES, RESULTS_DIR
from src.baseline.parser  import load_ud_sentences
from src.baseline.metrics import all_metrics


def compute_baseline(lang: str, split: str = "train") -> dict:
    """
    Load all sentences for a language, compute metrics for each,
    aggregate statistics, run sanity checks, and return the full results dict.
    """
    cfg  = LANGUAGES[lang]
    path = cfg[split]

    print(f"\n{'='*55}")
    print(f"  Language : {cfg['name']}  ({lang})")
    print(f"  Split    : {split}")
    print(f"  File     : {path}")
    print(f"{'='*55}\n")

    # ── 1. Collect per-sentence metric arrays ────────────────────────────────
    records = []
    for tokens in tqdm(load_ud_sentences(path), desc=f"  Processing {lang}", unit="sent"):
        records.append(all_metrics(tokens))

    if not records:
        raise RuntimeError(f"No sentences loaded from {path} — check file path and filters.")

    n = len(records)
    print(f"\n  Sentences kept after filter: {n:,}")

    # ── 2. Build per-metric arrays ───────────────────────────────────────────
    keys = ["tree_depth", "max_arity", "mean_arity", "dep_distance",
            "graph_density", "nonproj_ratio", "n_tokens"]

    arrays = {k: np.array([r[k] for r in records]) for k in keys}

    # ── 3. Aggregate statistics ──────────────────────────────────────────────
    stats_out = {}
    for k, arr in arrays.items():
        stats_out[k] = {
            "mean": float(np.mean(arr)),
            "std":  float(np.std(arr)),
            "min":  float(np.min(arr)),
            "max":  float(np.max(arr)),
            "p25":  float(np.percentile(arr, 25)),
            "p50":  float(np.percentile(arr, 50)),
            "p75":  float(np.percentile(arr, 75)),
        }

    # ── 4. DDM sanity check ──────────────────────────────────────────────────
    # Real mean dep distance must be LOWER than shuffled (random word order)
    observed_dd = float(np.mean(arrays["dep_distance"]))

    random_dds = []
    sample_sents = list(load_ud_sentences(path))
    sample_sents = random.sample(sample_sents, min(1000, len(sample_sents)))
    for tokens in sample_sents:
        ids     = [t["id"] for t in tokens]
        shuffled_ids = ids.copy()
        random.shuffle(shuffled_ids)
        pos_map = {old: new for old, new in zip(ids, shuffled_ids)}
        shuffled_dd = np.mean([abs(pos_map.get(t["head"], t["head"]) - pos_map[t["id"]])
                                for t in tokens if t["head"] != 0])
        random_dds.append(shuffled_dd)

    random_dd  = float(np.mean(random_dds))
    ddm_ratio  = observed_dd / random_dd if random_dd > 0 else 1.0

    ddm_pass = ddm_ratio < 1.0
    print(f"\n  [Sanity] DDM ratio:  {ddm_ratio:.3f}  {'PASS ✓' if ddm_pass else 'FAIL ✗'}")
    print(f"           observed mean dep dist : {observed_dd:.3f}")
    print(f"           random   mean dep dist : {random_dd:.3f}")
    print(f"           (ratio should be < 1.0)")

    # ── 5. Zipf sanity check ─────────────────────────────────────────────────
    # log(rank) vs log(freq) of dependency distances should be roughly linear (R² > 0.85)
    all_dists = []
    for tokens in sample_sents:
        for tok in tokens:
            if tok["head"] != 0:
                all_dists.append(abs(tok["head"] - tok["id"]))

    from collections import Counter
    freq = Counter(all_dists)
    sorted_freqs = sorted(freq.values(), reverse=True)
    if len(sorted_freqs) >= 4:
        log_rank = np.log(np.arange(1, len(sorted_freqs) + 1))
        log_freq = np.log(np.array(sorted_freqs, dtype=float))
        slope, intercept, r, p, se = stats.linregress(log_rank, log_freq)
        zipf_r2 = float(r ** 2)
    else:
        zipf_r2 = 0.0

    zipf_pass = zipf_r2 > 0.85
    print(f"\n  [Sanity] Zipf R²:    {zipf_r2:.3f}  {'PASS ✓' if zipf_pass else 'FAIL ✗'}")
    print(f"           (should be > 0.85 for human language data)")

    # ── 6. Assemble final output dict ────────────────────────────────────────
    result = {
        "language":    lang,
        "lang_name":   cfg["name"],
        "split":       split,
        "n_sentences": n,
        "metrics":     stats_out,
        "sanity": {
            "ddm_ratio":  ddm_ratio,
            "ddm_pass":   ddm_pass,
            "zipf_r2":    zipf_r2,
            "zipf_pass":  zipf_pass,
        },
        # Full arrays for KS tests in Phase 5
        "arrays": {k: arrays[k].tolist() for k in keys},
    }

    # ── 7. Save ──────────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"baseline_{lang}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(f"\n  Saved → {out_path}")
    _print_summary(result)
    return result


def _print_summary(result: dict):
    """Pretty-print key numbers after a run."""
    m = result["metrics"]
    print(f"\n  ┌─ Summary: {result['lang_name']} ({result['n_sentences']:,} sentences) ─────")
    print(f"  │  tree_depth     mean={m['tree_depth']['mean']:.2f}  std={m['tree_depth']['std']:.2f}")
    print(f"  │  max_arity      mean={m['max_arity']['mean']:.2f}  std={m['max_arity']['std']:.2f}")
    print(f"  │  dep_distance   mean={m['dep_distance']['mean']:.2f}  std={m['dep_distance']['std']:.2f}")
    print(f"  │  graph_density  mean={m['graph_density']['mean']:.4f}")
    print(f"  │  nonproj_ratio  mean={m['nonproj_ratio']['mean']:.3f}")
    print(f"  └{'─'*50}")


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute Phase 1 baseline stats")
    parser.add_argument("--lang", default="all", choices=["en","hi","cs","de","la","ru","sa","es","ur","all"],
                        help="Language to process (default: all)")
    parser.add_argument("--split", default="train", choices=["train", "dev"],
                        help="Treebank split to use (default: train)")
    args = parser.parse_args()

    langs = list(LANGUAGES.keys()) if args.lang == "all" else [args.lang]
    for lang in langs:
        compute_baseline(lang, split=args.split)

    print("\n  All done. Results saved to results/")
