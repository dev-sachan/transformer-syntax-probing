"""
src/probing/plotter.py

Generates heatmaps showing probe accuracy per layer × head.
This is a key paper figure — shows which heads are syntactic specialists.

Usage:
    python src/probing/plotter.py --model bert --lang en
    python src/probing/plotter.py --model bert --lang all
"""

import os, sys, json, argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import RESULTS_DIR, FIGURES_DIR

LANG_NAMES = {
    "en":"English","hi":"Hindi","cs":"Czech","de":"German",
    "la":"Latin","ru":"Russian","sa":"Sanskrit","es":"Spanish","ur":"Urdu"
}


def load_probing(model_key: str, lang: str) -> dict:
    path = os.path.join(RESULTS_DIR, f"probing_{model_key}_{lang}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path} — run probe_runner.py first")
    with open(path) as f:
        return json.load(f)


def plot_heatmap(model_key: str, lang: str):
    """
    12×12 heatmap: rows = layers (0–11), cols = heads (0–11)
    Cell colour = probe accuracy. Brighter = more syntactic.
    """
    data      = load_probing(model_key, lang)
    n_layers  = data["n_layers"]
    n_heads   = data["n_heads"]
    lang_name = LANG_NAMES.get(lang, lang)

    # Build matrix
    matrix = np.zeros((n_layers, n_heads))
    for key, info in data["heads"].items():
        l, h = info["layer"], info["head"]
        matrix[l, h] = info["accuracy"]

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=matrix.max())

    # Annotate cells
    for l in range(n_layers):
        for h in range(n_heads):
            val = matrix[l, h]
            color = "white" if val > matrix.max() * 0.7 else "black"
            ax.text(h, l, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    # Mark top-5 heads with a border
    top5 = data["ranked_heads"][:5]
    for entry in top5:
        l, h = entry["layer"], entry["head"]
        rect = plt.Rectangle((h - 0.5, l - 0.5), 1, 1,
                              fill=False, edgecolor="#3C3489",
                              linewidth=2.5)
        ax.add_patch(rect)

    ax.set_xticks(range(n_heads))
    ax.set_yticks(range(n_layers))
    ax.set_xticklabels([f"H{h}" for h in range(n_heads)], fontsize=9)
    ax.set_yticklabels([f"L{l}" for l in range(n_layers)], fontsize=9)
    ax.set_xlabel("Attention head", fontsize=11)
    ax.set_ylabel("Layer", fontsize=11)
    ax.set_title(
        f"Probe accuracy per head — {data['model'].split('/')[-1]} × {lang_name}\n"
        f"(purple border = top 5 syntactic heads)",
        fontsize=12
    )

    plt.colorbar(im, ax=ax, label="Probe accuracy")
    plt.tight_layout()

    out_dir = os.path.join(FIGURES_DIR, "probing")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"heatmap_{model_key}_{lang}.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {path}")
    plt.close(fig)


def plot_layer_summary(model_key: str, langs: list):
    """
    Line plot: mean probe accuracy per layer for each language.
    Shows at which layers syntactic information peaks.
    """
    COLORS = {
        "en":"#7F77DD","hi":"#1D9E75","cs":"#D85A30","de":"#BA7517",
        "la":"#185FA5","ru":"#993556","sa":"#3B6D11","es":"#5F5E5A","ur":"#0F6E56"
    }

    available = []
    for lang in langs:
        path = os.path.join(RESULTS_DIR, f"probing_{model_key}_{lang}.json")
        if os.path.exists(path):
            available.append(lang)

    if not available:
        print("  No probing results found.")
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    for lang in available:
        data     = load_probing(model_key, lang)
        n_layers = data["n_layers"]
        layer_means = [data["layer_summary"][str(l)]["mean_accuracy"]
                       if str(l) in data["layer_summary"]
                       else data["layer_summary"][l]["mean_accuracy"]
                       for l in range(n_layers)]
        ax.plot(range(n_layers), layer_means,
                marker="o", markersize=5,
                color=COLORS.get(lang, "#888"),
                label=LANG_NAMES.get(lang, lang),
                linewidth=1.5)

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Mean probe accuracy", fontsize=11)
    ax.set_title(
        f"Syntactic probe accuracy by layer — {model_key.upper()}\n"
        f"(peak = where syntax is most encoded)",
        fontsize=12
    )
    ax.set_xticks(range(12))
    ax.set_xticklabels([f"L{i}" for i in range(12)], fontsize=9)
    ax.legend(fontsize=9, ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out_dir = os.path.join(FIGURES_DIR, "probing")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"layer_summary_{model_key}.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert",
                        choices=["bert", "gpt2", "all"])
    parser.add_argument("--lang",  default="en",
                        choices=list(LANG_NAMES.keys()) + ["all"])
    args = parser.parse_args()

    models = ["bert", "gpt2"] if args.model == "all" else [args.model]
    langs  = list(LANG_NAMES.keys()) if args.lang == "all" else [args.lang]

    print("\nGenerating probing figures...\n")
    for model_key in models:
        for lang in langs:
            try:
                plot_heatmap(model_key, lang)
            except FileNotFoundError as e:
                print(f"  Skipping {model_key}×{lang}: {e}")
        plot_layer_summary(model_key, langs)

    print("\nDone.")
