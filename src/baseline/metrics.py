"""
src/baseline/metrics.py

One pure function per metric.
All functions take either:
  - a NetworkX DiGraph  (tree already built)
  - a list of token dicts  (raw sentence from parser.py)

Functions are independent — import and test them individually.
"""

import networkx as nx
from typing import List, Dict


# ── Graph builder ─────────────────────────────────────────────────────────────

def sentence_to_digraph(tokens: List[Dict]) -> nx.DiGraph:
    """
    Convert a sentence (list of token dicts) into a NetworkX DiGraph.

    Nodes  = token ids (integers, 1-based)
    Edges  = (head_id → dependent_id)  labelled with 'deprel'
    Node 0 = virtual ROOT (no word, just an anchor)

    Example:
        "cat sat"  →  edges: (2→1, nsubj)  meaning sat→cat
    """
    G = nx.DiGraph()

    # Add virtual root
    G.add_node(0, form="ROOT")

    # Add all word nodes
    for tok in tokens:
        G.add_node(tok["id"], form=tok["form"], deprel=tok["deprel"])

    # Add dependency arcs  head → dependent
    for tok in tokens:
        G.add_edge(tok["head"], tok["id"], deprel=tok["deprel"])

    return G


# ── Metric functions ──────────────────────────────────────────────────────────

def tree_depth(G: nx.DiGraph) -> int:
    """
    Longest path from ROOT (node 0) to any leaf.

    In a well-formed UD tree this equals the number of levels minus 1.
    Human languages: typically 3–7.
    """
    try:
        return nx.dag_longest_path_length(G)
    except nx.NetworkXError:
        # Graph has a cycle (shouldn't happen in UD, but be safe)
        return -1


def max_arity(G: nx.DiGraph) -> int:
    """
    Maximum number of children (out-degree) any single node has.
    Excludes the virtual ROOT node (id=0) to stay fair.

    Human languages: typically max 3–5.
    AI trees: often 8–15 (too bushy).
    """
    # out_degree for nodes that are actual words (id > 0)
    degrees = [G.out_degree(n) for n in G.nodes() if n != 0]
    return max(degrees) if degrees else 0


def mean_arity(G: nx.DiGraph) -> float:
    """
    Mean out-degree across all non-root nodes that have at least one child.
    Ignores leaf nodes (out-degree 0) — we care about how "wide" branching nodes are.
    """
    branching = [G.out_degree(n) for n in G.nodes() if n != 0 and G.out_degree(n) > 0]
    return sum(branching) / len(branching) if branching else 0.0


def dependency_distance(tokens: List[Dict]) -> float:
    """
    Mean |head_position - dependent_position| across all arcs.

    This is the core DDM metric. Human languages average 2.5–3.5.
    Computed on the raw token list (not the graph) because we need
    the original linear positions.
    """
    distances = []
    for tok in tokens:
        if tok["head"] != 0:  # skip root arc
            distances.append(abs(tok["head"] - tok["id"]))
    return sum(distances) / len(distances) if distances else 0.0


def graph_density(G: nx.DiGraph) -> float:
    """
    |edges| / (|nodes| * (|nodes| - 1))

    For a perfect tree with n nodes: density = (n-1) / (n*(n-1)) = 1/n
    So for a 10-word sentence: human density ≈ 0.1
    AI all-head average trees will be much denser (0.3–0.6).
    """
    n = G.number_of_nodes()
    e = G.number_of_edges()
    if n <= 1:
        return 0.0
    return e / (n * (n - 1))


def nonprojective_ratio(tokens: List[Dict]) -> float:
    """
    Fraction of arcs that are non-projective.

    Arc (i, j) is non-projective if there exists a word k between i and j
    such that k is NOT dominated by the head of the arc.

    Human UD: typically 5–15% non-projective.
    Hindi tends to be higher (~20%) due to freer word order.
    """
    arcs = [(tok["head"], tok["id"]) for tok in tokens if tok["head"] != 0]
    n_nonproj = 0

    for (h, d) in arcs:
        lo, hi = min(h, d), max(h, d)
        for tok in tokens:
            k = tok["id"]
            if lo < k < hi:
                # k is between h and d — check if its own head is also between lo and hi
                if not (lo <= tok["head"] <= hi):
                    n_nonproj += 1
                    break  # one crossing is enough to mark this arc

    return n_nonproj / len(arcs) if arcs else 0.0


# ── Convenience: compute all metrics for one sentence ────────────────────────

def all_metrics(tokens: List[Dict]) -> Dict:
    """
    Run every metric on one sentence and return a flat dict of results.
    This is what runner.py calls in a loop over all sentences.
    """
    G = sentence_to_digraph(tokens)
    return {
        "n_tokens":        len(tokens),
        "tree_depth":      tree_depth(G),
        "max_arity":       max_arity(G),
        "mean_arity":      mean_arity(G),
        "dep_distance":    dependency_distance(tokens),
        "graph_density":   graph_density(G),
        "nonproj_ratio":   nonprojective_ratio(tokens),
    }


# ── Unit tests (run with: python metrics.py) ──────────────────────────────────
if __name__ == "__main__":
    # "The cat sat on the mat" (punct already removed = 6 tokens)
    # sat(3) is root, cat(2)->sat nsubj, The(1)->cat det, on(4)->sat obl, mat(6)->on nmod, the(5)->mat det
    example = [
        {"id": 1, "form": "The",  "head": 2, "deprel": "det"},
        {"id": 2, "form": "cat",  "head": 3, "deprel": "nsubj"},
        {"id": 3, "form": "sat",  "head": 0, "deprel": "root"},
        {"id": 4, "form": "on",   "head": 3, "deprel": "obl"},
        {"id": 5, "form": "the",  "head": 6, "deprel": "det"},
        {"id": 6, "form": "mat",  "head": 4, "deprel": "nmod"},
    ]

    m = all_metrics(example)
    print("\nMetrics for: 'The cat sat on the mat'")
    print("-" * 38)
    for k, v in m.items():
        print(f"  {k:<18} {v:.4f}" if isinstance(v, float) else f"  {k:<18} {v}")

    # Expected:
    # tree_depth    = 3  (root→on→mat→the)
    # max_arity     = 2  (sat has children: cat, on)
    # dep_distance  = mean(|2-1|, |3-2|, |3-4|, |4-6|, |6-5|) = mean(1,1,1,2,1) = 1.2
    print("\nExpected tree_depth=3, max_arity=2, dep_distance≈1.2")
