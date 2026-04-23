"""
src/analysis/plotter.py

Generates the final paper figures from Phase 5 comparison results.

Figures produced:
  1. Violin plot — tree depth across all 4 conditions × all languages
  2. Violin plot — max arity across all 4 conditions × all languages
  3. Bar chart — KS distance from gold (lower = closer to human)
  4. Scatter — UAS vs mean depth per condition
  5. Summary table figure — all metrics × all conditions

Usage:
    python src/analysis/plotter.py --model bert
    python src/analysis/plotter.py --model all
"""

import os, sys, json, argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import LANGUAGES, RESULTS_DIR, FIGURES_DIR

LANG_NAMES = {
    "en":"English","hi":"Hindi","cs":"Czech","de":"German",
    "la":"Latin","ru":"Russian","sa":"Sanskrit","es":"Spanish","ur":"Urdu"
}

CONDITION_COLORS = {
    "gold":         "#085041",
    "all_heads_avg":"#B4B2A9",
    "best_head":    "#7F77DD",
    "top_5":        "#D85A30",
    "top_10":       "#EF9F27",
    "top_20":       "#378ADD",
}
CONDITION_LABELS = {
    "gold":         "Gold UD (human)",
    "all_heads_avg":"All-head avg",
    "best_head":    "Best head",
    "top_5":        "Top-5 heads",
    "top_10":       "Top-10 heads",
    "top_20":       "Top-20 heads",
}

plt.rcParams.update({
    "font.family":"sans-serif","font.size":10,
    "axes.spines.top":False,"axes.spines.right":False,
    "figure.dpi":150,
})


def load_comparison(model_key: str, lang: str) -> dict:
    path = os.path.join(RESULTS_DIR, f"comparison_{model_key}_{lang}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_baseline(lang: str) -> dict:
    path = os.path.join(RESULTS_DIR, f"baseline_{lang}.json")
    with open(path) as f:
        return json.load(f)


def plot_ks_comparison(model_key: str, langs: list):
    """
    Bar chart: KS distance from gold UD trees per condition per language.
    Lower bar = closer to human = better.
    This is the key paper figure answering the research question.
    """
    available = [l for l in langs
                 if os.path.exists(os.path.join(RESULTS_DIR, f"comparison_{model_key}_{l}.json"))]
    if not available:
        return

    conditions = ["all_heads_avg","best_head","top_5","top_10","top_20"]
    metrics    = ["tree_depth","max_arity","dep_distance"]
    metric_labels = {"tree_depth":"Tree depth","max_arity":"Max arity","dep_distance":"Dep distance"}

    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
    fig.suptitle(f"KS distance from gold UD trees — {model_key.upper()}\n"
                 f"(lower = more similar to human language)", fontsize=12)

    for ax, metric in zip(axes, metrics):
        x     = np.arange(len(available))
        width = 0.15
        for i, cond in enumerate(conditions):
            ks_vals = []
            for lang in available:
                data = load_comparison(model_key, lang)
                if data and cond in data["conditions"]:
                    ks_vals.append(data["conditions"][cond][metric].get("ks_stat", 1.0))
                else:
                    ks_vals.append(1.0)
            offset = (i - len(conditions)/2 + 0.5) * width
            bars = ax.bar(x + offset, ks_vals, width,
                          color=CONDITION_COLORS[cond],
                          label=CONDITION_LABELS[cond],
                          alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels([LANG_NAMES.get(l, l) for l in available],
                           rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("KS distance from gold" if metric == metrics[0] else "")
        ax.set_title(metric_labels[metric])
        ax.set_ylim(0, 1.05)

    handles = [mpatches.Patch(color=CONDITION_COLORS[c], label=CONDITION_LABELS[c])
               for c in conditions]
    fig.legend(handles=handles, loc="upper right", fontsize=8, ncol=1,
               bbox_to_anchor=(1.0, 0.95))
    plt.tight_layout()
    _save(fig, f"phase5_ks_comparison_{model_key}")


def plot_metric_comparison(model_key: str, langs: list):
    """
    Grouped bar chart showing mean metric values per condition.
    Shows absolute values — lets you see where each condition sits
    relative to human baseline.
    """
    available = [l for l in langs
                 if os.path.exists(os.path.join(RESULTS_DIR, f"comparison_{model_key}_{l}.json"))]
    if not available:
        return

    conditions  = ["all_heads_avg","top_5","top_10","top_20","best_head"]
    metrics     = [("tree_depth","Tree depth"), ("max_arity","Max arity"),
                   ("dep_distance","Dep distance")]

    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 5))
    fig.suptitle(f"Mean structural metrics: AI conditions vs human gold — {model_key.upper()}",
                 fontsize=12)

    for ax, (metric, label) in zip(axes, metrics):
        x     = np.arange(len(available))
        width = 0.13

        # Human gold line
        gold_vals = []
        for lang in available:
            bl = load_baseline(lang)
            gold_vals.append(bl["metrics"][metric]["mean"])
        ax.plot(x, gold_vals, "o--", color=CONDITION_COLORS["gold"],
                linewidth=2, markersize=7, label="Gold UD (human)", zorder=5)

        for i, cond in enumerate(conditions):
            vals = []
            for lang in available:
                data = load_comparison(model_key, lang)
                if data and cond in data["conditions"]:
                    vals.append(data["conditions"][cond][metric].get("mean", 0))
                else:
                    vals.append(0)
            offset = (i - len(conditions)/2 + 0.5) * width
            ax.bar(x + offset, vals, width,
                   color=CONDITION_COLORS[cond],
                   label=CONDITION_LABELS[cond], alpha=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels([LANG_NAMES.get(l, l) for l in available],
                           rotation=35, ha="right", fontsize=9)
        ax.set_ylabel(label if metric == metrics[0][0] else "")
        ax.set_title(label)

    handles = [mpatches.Patch(color=CONDITION_COLORS["gold"],
                               label="Gold UD (human)")] + \
              [mpatches.Patch(color=CONDITION_COLORS[c],
                               label=CONDITION_LABELS[c]) for c in conditions]
    fig.legend(handles=handles, loc="upper right", fontsize=8, ncol=1,
               bbox_to_anchor=(1.01, 0.95))
    plt.tight_layout()
    _save(fig, f"phase5_metric_comparison_{model_key}")


def plot_uas_depth_scatter(model_key: str, langs: list):
    """
    Scatter: UAS (x) vs depth gap from gold (y) per condition per language.
    Ideal point: high UAS, small depth gap (top-left of the plot).
    """
    available = [l for l in langs
                 if os.path.exists(os.path.join(RESULTS_DIR, f"comparison_{model_key}_{l}.json"))]
    if not available:
        return

    conditions = ["all_heads_avg","best_head","top_5","top_10","top_20"]
    fig, ax    = plt.subplots(figsize=(9, 6))
    ax.set_title(f"UAS vs depth gap from human gold — {model_key.upper()}\n"
                 f"(ideal: high UAS, small gap → top-left)", fontsize=11)

    for cond in conditions:
        uas_vals, gap_vals, labels_list = [], [], []
        for lang in available:
            data = load_comparison(model_key, lang)
            if not data or cond not in data["conditions"]:
                continue
            uas_ = data["conditions"][cond]["uas"]["mean"]
            depth_ai   = data["conditions"][cond]["tree_depth"]["mean"]
            depth_gold = data["gold_means"]["tree_depth"]
            gap        = abs(depth_ai - depth_gold)
            uas_vals.append(uas_)
            gap_vals.append(gap)
            labels_list.append(LANG_NAMES.get(lang, lang)[:2])

        if uas_vals:
            ax.scatter(uas_vals, gap_vals,
                       color=CONDITION_COLORS[cond],
                       s=80, alpha=0.8, zorder=3,
                       label=CONDITION_LABELS[cond])
            for x, y, lbl in zip(uas_vals, gap_vals, labels_list):
                ax.annotate(lbl, (x, y), fontsize=7,
                            xytext=(4, 4), textcoords="offset points",
                            color=CONDITION_COLORS[cond])

    ax.axhline(0, color="#085041", linewidth=1.5, linestyle="--",
               label="Gold UD (depth gap = 0)", alpha=0.7)
    ax.set_xlabel("UAS (higher = more correct arcs)", fontsize=10)
    ax.set_ylabel("Depth gap from gold |AI - human|", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    _save(fig, f"phase5_uas_depth_scatter_{model_key}")


def plot_summary_table(model_key: str, langs: list):
    """
    Text summary table figure — all metrics × all conditions for the paper.
    """
    available = [l for l in langs
                 if os.path.exists(os.path.join(RESULTS_DIR, f"comparison_{model_key}_{l}.json"))]
    if not available:
        return

    conditions = ["all_heads_avg","top_5","top_10","top_20","best_head"]
    metrics    = ["tree_depth","max_arity","dep_distance"]

    # Collect KS stats averaged across languages
    rows = []
    header = ["Condition"] + [f"KS({m[:4]})" for m in metrics] + ["UAS"]
    rows.append(header)

    for cond in conditions:
        row = [CONDITION_LABELS[cond]]
        for metric in metrics:
            ks_vals = []
            for lang in available:
                data = load_comparison(model_key, lang)
                if data and cond in data["conditions"]:
                    ks_vals.append(data["conditions"][cond][metric].get("ks_stat", 1.0))
            row.append(f"{np.mean(ks_vals):.3f}" if ks_vals else "—")
        uas_vals = []
        for lang in available:
            data = load_comparison(model_key, lang)
            if data and cond in data["conditions"]:
                uas_vals.append(data["conditions"][cond]["uas"]["mean"])
        row.append(f"{np.mean(uas_vals):.3f}" if uas_vals else "—")
        rows.append(row)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    tbl = ax.table(cellText=rows[1:], colLabels=rows[0],
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.8)

    # Color header
    for j in range(len(header)):
        tbl[0, j].set_facecolor("#3C3489")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # Highlight best (lowest KS) per metric column
    for col_idx in range(1, len(header)):
        vals = []
        for row_idx in range(1, len(rows)):
            try:
                vals.append(float(rows[row_idx][col_idx]))
            except:
                vals.append(float("inf"))
        best_row = np.argmin(vals) + 1
        tbl[best_row, col_idx].set_facecolor("#E1F5EE")

    ax.set_title(f"Phase 5 Summary — {model_key.upper()} (averaged across {len(available)} languages)\n"
                 f"KS distance from gold: lower = more similar to human trees",
                 fontsize=11, pad=20)
    plt.tight_layout()
    _save(fig, f"phase5_summary_table_{model_key}")


def _save(fig, name: str):
    out_dir = os.path.join(FIGURES_DIR, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert", choices=["bert","gpt2","all"])
    args = parser.parse_args()

    models = ["bert","gpt2"] if args.model == "all" else [args.model]
    all_langs = list(LANG_NAMES.keys())

    print("\nGenerating Phase 5 figures...\n")
    for model_key in models:
        plot_ks_comparison(model_key, all_langs)
        plot_metric_comparison(model_key, all_langs)
        plot_uas_depth_scatter(model_key, all_langs)
        plot_summary_table(model_key, all_langs)
    print("\nDone.")
