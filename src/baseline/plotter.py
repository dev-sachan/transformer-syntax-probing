"""
src/baseline/plotter.py

Generates all baseline figures from saved results/baseline_{lang}.json files.
Saves to figures/baseline/ as both PDF and PNG.

Usage:
    python src/baseline/plotter.py
"""

import os, sys, json
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import RESULTS_DIR, FIGURES_DIR

# ── Colors and labels for all 9 languages ─────────────────────────────────────
LANG_COLORS = {
    "en": "#7F77DD",
    "hi": "#1D9E75",
    "cs": "#D85A30",
    "de": "#BA7517",
    "la": "#185FA5",
    "ru": "#993556",
    "sa": "#3B6D11",
    "es": "#5F5E5A",
    "ur": "#0F6E56",
}
LANG_LABELS = {
    "en": "English",
    "hi": "Hindi",
    "cs": "Czech",
    "de": "German",
    "la": "Latin",
    "ru": "Russian",
    "sa": "Sanskrit",
    "es": "Spanish",
    "ur": "Urdu",
}

ALL_LANGS = ("en", "hi", "cs", "de", "la", "ru", "sa", "es", "ur")

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
})


# ── Loader ────────────────────────────────────────────────────────────────────

def load_result(lang: str) -> dict:
    path = os.path.join(RESULTS_DIR, f"baseline_{lang}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run runner.py first — missing {path}")
    with open(path) as f:
        return json.load(f)


# ── Figure 1 — metric distributions ──────────────────────────────────────────

def plot_distributions(langs=ALL_LANGS):
    """
    One histogram per metric, all languages overlaid.
    Shows how tightly human trees cluster across 9 languages.
    """
    metrics_to_plot = [
        ("tree_depth",    "Tree depth",          "Depth (levels)"),
        ("max_arity",     "Max arity",            "Max children per node"),
        ("dep_distance",  "Dependency distance",  "Mean |head - dep| (tokens)"),
        ("graph_density", "Graph density",        "Density"),
        ("nonproj_ratio", "Non-projective %",     "Fraction of arcs"),
    ]

    # Only load languages that have a results file
    available = [l for l in langs if os.path.exists(
        os.path.join(RESULTS_DIR, f"baseline_{l}.json"))]
    results = {lang: load_result(lang) for lang in available}

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(20, 4))
    fig.suptitle("Human baseline — distribution of structural metrics (all 9 languages)",
                 fontsize=13, y=1.02)

    for ax, (key, title, xlabel) in zip(axes, metrics_to_plot):
        for lang in available:
            arr = np.array(results[lang]["arrays"][key])
            ax.hist(arr, bins=30, alpha=0.45,
                    color=LANG_COLORS[lang],
                    label=LANG_LABELS[lang],
                    density=True, edgecolor="none")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=10)
        if key == metrics_to_plot[0][0]:
            ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    _save(fig, "01_metric_distributions")


# ── Figure 2 — violin comparison ──────────────────────────────────────────────

def plot_violin_comparison(langs=ALL_LANGS):
    """
    Violin plot: all languages side by side for each metric.
    Shows the tight human range — key paper figure.
    """
    metrics_to_plot = [
        ("tree_depth",    "Tree depth"),
        ("max_arity",     "Max arity"),
        ("dep_distance",  "Dep distance"),
        ("nonproj_ratio", "Non-proj ratio"),
    ]

    available = [l for l in langs if os.path.exists(
        os.path.join(RESULTS_DIR, f"baseline_{l}.json"))]
    results = {lang: load_result(lang) for lang in available}

    n = len(available)
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(18, 5))
    fig.suptitle("Structural metric comparison across all languages (human baseline)",
                 fontsize=13)

    for ax, (key, title) in zip(axes, metrics_to_plot):
        data      = [np.array(results[lang]["arrays"][key]) for lang in available]
        positions = list(range(1, n + 1))
        colors    = [LANG_COLORS[lang] for lang in available]
        labels    = [LANG_LABELS[lang] for lang in available]

        parts = ax.violinplot(data, positions=positions,
                              showmedians=True, showextrema=False)
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.5)

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        if key == metrics_to_plot[0][0]:
            ax.set_ylabel("Value", fontsize=10)

    plt.tight_layout()
    _save(fig, "02_violin_comparison")


# ── Figure 3 — Zipf check ─────────────────────────────────────────────────────

def plot_zipf_check(langs=ALL_LANGS):
    """
    Log-log plot of dependency distance rank vs frequency.
    Should be roughly linear (Zipf's Law) for all human languages.
    """
    from collections import Counter

    available = [l for l in langs if os.path.exists(
        os.path.join(RESULTS_DIR, f"baseline_{l}.json"))]

    ncols = min(5, len(available))
    nrows = (len(available) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4, nrows * 3.5))
    axes = np.array(axes).flatten()

    fig.suptitle("Zipf's Law check — dependency distances (sanity check)",
                 fontsize=13, y=1.01)

    for i, lang in enumerate(available):
        ax     = axes[i]
        result = load_result(lang)
        dists  = result["arrays"]["dep_distance"]

        freq         = Counter([round(d, 1) for d in dists])
        sorted_freqs = sorted(freq.values(), reverse=True)
        log_rank     = np.log(np.arange(1, len(sorted_freqs) + 1))
        log_freq     = np.log(np.array(sorted_freqs, dtype=float) + 1e-9)

        ax.scatter(log_rank, log_freq, s=8,
                   color=LANG_COLORS[lang], alpha=0.7)
        coeffs = np.polyfit(log_rank, log_freq, 1)
        ax.plot(log_rank, np.polyval(coeffs, log_rank),
                "--", color="black", linewidth=1, alpha=0.6,
                label=f"slope={coeffs[0]:.2f}")

        r2   = result["sanity"]["zipf_r2"]
        flag = "PASS" if result["sanity"]["zipf_pass"] else "FAIL"
        ax.set_title(f"{LANG_LABELS[lang]}  R²={r2:.3f} {flag}", fontsize=10)
        ax.set_xlabel("log(rank)", fontsize=9)
        ax.set_ylabel("log(freq)", fontsize=9)
        ax.legend(fontsize=8)

    # Hide unused axes
    for j in range(len(available), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    _save(fig, "03_zipf_check")


# ── Figure 4 — DDM summary bar chart ─────────────────────────────────────────

def plot_ddm_summary(langs=ALL_LANGS):
    """
    Bar chart comparing observed vs random dep distance per language.
    Visually shows how much humans beat random word order.
    """
    available = [l for l in langs if os.path.exists(
        os.path.join(RESULTS_DIR, f"baseline_{l}.json"))]
    results = {lang: load_result(lang) for lang in available}

    labels   = [LANG_LABELS[l] for l in available]
    observed = [results[l]["metrics"]["dep_distance"]["mean"] for l in available]
    random_v = [results[l]["sanity"]["ddm_ratio"] *
                results[l]["metrics"]["dep_distance"]["mean"] /
                results[l]["sanity"]["ddm_ratio"]
                if results[l]["sanity"]["ddm_ratio"] > 0 else 0
                for l in available]

    # Recompute random from ratio: random = observed / ratio
    random_v = [results[l]["metrics"]["dep_distance"]["mean"] /
                results[l]["sanity"]["ddm_ratio"]
                for l in available]

    x   = np.arange(len(available))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))

    bars1 = ax.bar(x - w/2, observed, w, label="Observed (human)",
                   color=[LANG_COLORS[l] for l in available], alpha=0.85)
    bars2 = ax.bar(x + w/2, random_v, w, label="Random word order",
                   color="lightgray", alpha=0.85, edgecolor="gray")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean dependency distance (tokens)")
    ax.set_title("DDM sanity check — humans vs random word order\n"
                 "(human bars always shorter = Dependency Distance Minimization confirmed)",
                 fontsize=11)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "04_ddm_summary")


# ── Saver ─────────────────────────────────────────────────────────────────────

def _save(fig, name: str):
    out_dir = os.path.join(FIGURES_DIR, "baseline")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved → {path}")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nGenerating baseline figures...\n")
    plot_distributions()
    plot_violin_comparison()
    plot_zipf_check()
    plot_ddm_summary()
    print("\nAll figures saved to figures/baseline/")