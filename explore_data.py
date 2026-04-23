"""
explore_data.py  —  place this in your lm1/ root folder

Prints sample sentences + their dependency trees from the UD treebanks.

Usage:
    python explore_data.py           # shows 5 sentences from English
    python explore_data.py --lang hi # shows 5 sentences from Hindi
    python explore_data.py --n 10    # shows 10 sentences
"""

import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.baseline.parser  import load_ud_sentences
from src.baseline.metrics import sentence_to_digraph, all_metrics
from config import LANGUAGES
import networkx as nx


# ── Colours for Windows terminal (safe fallback if not supported) ─────────────
def c(text, code): 
    try:    return f"\033[{code}m{text}\033[0m"
    except: return text

PURPLE = lambda t: c(t, "95")
TEAL   = lambda t: c(t, "96")
YELLOW = lambda t: c(t, "93")
GRAY   = lambda t: c(t, "90")
BOLD   = lambda t: c(t, "1")


def print_sentence(tokens, sent_num):
    """Print the raw sentence words in a coloured line."""
    words = " ".join(BOLD(tok["form"]) for tok in tokens)
    print(f"\n  {YELLOW(f'Sentence {sent_num}')}  ({len(tokens)} tokens)")
    print(f"  {words}\n")


def print_conllu_table(tokens):
    """Print the raw CoNLL-U style table for this sentence."""
    print(f"  {GRAY('─'*58)}")
    print(f"  {GRAY('ID'):<6} {GRAY('WORD'):<18} {GRAY('HEAD'):<6} {GRAY('DEPREL')}")
    print(f"  {GRAY('─'*58)}")
    for tok in tokens:
        head_word = next((t["form"] for t in tokens if t["id"] == tok["head"]), "ROOT")
        print(f"  {TEAL(str(tok['id'])):<15} "
              f"{tok['form']:<18} "
              f"{PURPLE(str(tok['head'])):<15} "
              f"{tok['deprel']}  {GRAY(f'← {head_word}')}")
    print(f"  {GRAY('─'*58)}")


def print_tree_ascii(tokens):
    """
    Print the dependency tree as a simple ASCII indented tree.
    ROOT is at top, children indented underneath their head.
    """
    G = sentence_to_digraph(tokens)
    id_to_form = {0: "ROOT"}
    id_to_rel  = {0: "root"}
    for tok in tokens:
        id_to_form[tok["id"]] = tok["form"]
        id_to_rel[tok["id"]]  = tok["deprel"]

    print(f"\n  {BOLD('Dependency tree:')}")
    print(f"  {GRAY('(indented = child of the node above it)')}\n")

    visited = set()

    def draw(node_id, prefix="", is_last=True):
        if node_id in visited:
            return
        visited.add(node_id)

        connector = "└── " if is_last else "├── "
        form      = id_to_form.get(node_id, "?")
        rel       = id_to_rel.get(node_id, "")

        if node_id == 0:
            print(f"  {YELLOW('ROOT')}")
        else:
            print(f"  {GRAY(prefix)}{GRAY(connector)}"
                  f"{BOLD(form)} {TEAL(f'[{rel}]')} {GRAY(f'#{node_id}')}")

        children = sorted(G.successors(node_id))
        for i, child in enumerate(children):
            last   = (i == len(children) - 1)
            ext    = "    " if is_last else "│   "
            draw(child, prefix + ext, last)

    draw(0)


def print_metrics(tokens):
    """Print the structural metrics for this sentence."""
    m = all_metrics(tokens)
    print(f"\n  {BOLD('Metrics:')}")
    print(f"  {GRAY('─'*40)}")
    items = [
        ("depth",        m["tree_depth"]),
        ("max arity",    m["max_arity"]),
        ("mean arity",   f"{m['mean_arity']:.2f}"),
        ("dep distance", f"{m['dep_distance']:.2f}"),
        ("density",      f"{m['graph_density']:.4f}"),
        ("non-proj %",   f"{m['nonproj_ratio']*100:.1f}%"),
    ]
    for label, val in items:
        bar_val = val if isinstance(val, int) else float(str(val).replace("%",""))
        print(f"  {label:<16} {PURPLE(str(val))}")
    print(f"  {GRAY('─'*40)}")


def explore(lang: str, n: int, split: str):
    cfg  = LANGUAGES[lang]
    path = cfg[split]

    print(f"\n{'='*60}")
    print(f"  {BOLD('UD Treebank Explorer')}")
    print(f"  Language : {BOLD(cfg['name'])} ({lang})")
    print(f"  Split    : {split}")
    print(f"  Showing  : {n} sentences")
    print(f"{'='*60}")

    count = 0
    for tokens in load_ud_sentences(path):
        print_sentence(tokens, count + 1)
        print_conllu_table(tokens)
        print_tree_ascii(tokens)
        print_metrics(tokens)

        count += 1
        if count >= n:
            break

        print(f"\n  {GRAY('─'*60)}")
        input(f"  {GRAY('Press Enter for next sentence  (Ctrl+C to stop)...')}")

    print(f"\n\n  Done — showed {count} sentences from {cfg['name']}.\n")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Explore UD treebank sentences visually")
    p.add_argument("--lang",  default="en", choices=["en", "hi"], help="Language (default: en)")
    p.add_argument("--n",     default=5,    type=int,             help="Number of sentences (default: 5)")
    p.add_argument("--split", default="train", choices=["train", "dev", "test"], help="Split (default: train)")
    args = p.parse_args()

    explore(args.lang, args.n, args.split)
