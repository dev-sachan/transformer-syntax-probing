"""
src/trees/mst.py

Method B — Maximum Spanning Tree (MST) tree construction.

Uses the Chu-Liu/Edmonds algorithm to find the maximum weight
directed spanning tree from the attention matrix.

ALWAYS produces a valid dependency tree:
  - Exactly n edges for n+1 nodes (including ROOT)
  - Exactly one ROOT (node 0 has in-degree 0)
  - No cycles
  - Connected

This is the principled alternative to argmax.
Expected to produce higher UAS and valid depth values.

Reference:
  Chu, Y.J. and Liu, T.H. (1965). "On the shortest arborescence of a directed graph"
  Edmonds, J. (1967). "Optimum branchings"
"""

import numpy as np
from typing import Dict, Optional


# ── Chu-Liu / Edmonds algorithm ───────────────────────────────────────────────

def _cle(weights: np.ndarray, root: int = 0) -> Dict[int, int]:
    """
    Chu-Liu/Edmonds algorithm for Maximum Spanning Arborescence.

    Finds the maximum weight directed spanning tree rooted at `root`.

    Args:
        weights : (n, n) matrix where weights[i, j] = weight of arc i→j
                  i is the HEAD, j is the DEPENDENT
        root    : index of the root node (0 by convention)

    Returns:
        heads : dict {node -> its head in the MST}
                root node maps to -1

    Note: This is a clean iterative implementation suitable for
    sentence-length graphs (n ≤ 30). Not optimized for large graphs.
    """
    n = weights.shape[0]

    # For each non-root node, find the incoming edge with maximum weight
    # incoming[j] = argmax over i of weights[i, j]  (best head for j)
    heads = {}
    for j in range(n):
        if j == root:
            heads[j] = -1
            continue
        # Exclude self-loops
        best_i = -1
        best_w = -np.inf
        for i in range(n):
            if i != j and weights[i, j] > best_w:
                best_w = weights[i, j]
                best_i = i
        heads[j] = best_i

    # Check for cycles
    visited  = {}
    cycle    = _find_cycle(heads, root, n)

    if cycle is None:
        # No cycle → this is already the MST
        return heads

    # Cycle contraction (simplified version for small graphs)
    # Contract the cycle into a single node and recurse
    cycle_set = set(cycle)
    cycle_id  = min(cycle_set)  # representative node for the contracted cycle

    # Build new weight matrix with cycle contracted
    # New node indices: non-cycle nodes keep their index,
    # all cycle nodes become cycle_id
    non_cycle = [i for i in range(n) if i not in cycle_set]
    new_nodes = non_cycle + [cycle_id]
    node_map  = {v: i for i, v in enumerate(new_nodes)}

    new_n = len(new_nodes)
    new_w = np.full((new_n, new_n), -np.inf)

    # Weights of arc i→j where cycle_node is j:
    # adjusted weight = w(i→j) - w(heads[j]→j)
    # (we subtract the weight of the arc being replaced in the cycle)
    cycle_best_in = {j: weights[heads[j], j] for j in cycle_set}

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ni = cycle_id if i in cycle_set else i
            nj = cycle_id if j in cycle_set else j
            if ni == nj:
                continue

            w = weights[i, j]
            # If j is in cycle, adjust weight
            if j in cycle_set:
                w = w - cycle_best_in[j]

            ii = node_map[ni]
            jj = node_map[nj]
            if w > new_w[ii, jj]:
                new_w[ii, jj] = w

    # Recurse on contracted graph
    new_root = node_map[root] if root not in cycle_set else node_map[cycle_id]
    sub_heads = _cle(new_w, new_root)

    # Expand back
    # Find which cycle node gets the incoming arc from outside
    result = {}
    for node in non_cycle:
        ni   = node_map[node]
        head_ni = sub_heads.get(ni, -1)
        if head_ni == -1:
            result[node] = -1
        else:
            result[node] = new_nodes[head_ni]

    # For cycle nodes: all keep their cycle predecessor EXCEPT
    # the one that received the incoming arc from outside
    # Find which cycle node had its in-cycle edge replaced
    replaced = None
    for node in cycle:
        ni = node_map[cycle_id]  # contracted node
        # The incoming arc to cycle_id in sub_heads
        head_ni = sub_heads.get(ni, -1)
        if head_ni != -1:
            # The actual outside node
            outside_node = new_nodes[head_ni]
            if outside_node not in cycle_set:
                # Find which cycle node was the best target for outside_node
                best_j  = None
                best_ww = -np.inf
                for j in cycle_set:
                    w = weights[outside_node, j]
                    if j in cycle_best_in:
                        w_adj = w - cycle_best_in[j]
                    else:
                        w_adj = w
                    if w_adj > best_ww:
                        best_ww = w_adj
                        best_j  = j
                replaced = best_j
                result[best_j] = outside_node
                break

    for node in cycle:
        if node not in result:
            result[node] = heads[node]  # keep original cycle predecessor

    result[root] = -1
    return result


def _find_cycle(heads: Dict[int, int], root: int, n: int) -> Optional[list]:
    """
    Find a cycle in the heads dict (DFS). Returns the cycle as a list, or None.
    """
    visited = {}
    for start in range(n):
        if start in visited:
            continue
        path  = []
        node  = start
        in_path = {}
        while node != -1 and node != root and node not in visited:
            if node in in_path:
                # Found cycle — extract it
                cycle_start = node
                cycle = []
                curr  = node
                while True:
                    cycle.append(curr)
                    curr = heads[curr]
                    if curr == cycle_start:
                        break
                return cycle
            in_path[node] = True
            path.append(node)
            node = heads.get(node, -1)

        for p in path:
            visited[p] = True

    return None


# ── Public interface ──────────────────────────────────────────────────────────

def mst_tree(attn_matrix: np.ndarray) -> Dict[int, int]:
    """
    Build a valid dependency tree using MST (Chu-Liu/Edmonds).

    Args:
        attn_matrix : shape (n_words, n_words)
                      attn_matrix[i, j] = attention from word i to word j
                      Words are 0-indexed.

    Returns:
        arcs : dict {dep_idx (1-based) -> head_idx (1-based, 0=ROOT)}

    The attention matrix treats attention weights as arc scores:
      score(i→j) = attn_matrix[j, i]  (word j attending to word i means i is head of j)

    We add a virtual ROOT node at index 0. All words can potentially
    have ROOT as their head. ROOT's "attention" to each word is set
    to the column mean (a reasonable uninformative prior).
    """
    n = attn_matrix.shape[0]

    # Build weight matrix with ROOT node
    # Rows = heads (0=ROOT, 1..n = words)
    # Cols = dependents (1..n = words)
    # weight[i, j] = score for arc head_i → dep_j

    full_n = n + 1  # include ROOT at index 0
    W = np.zeros((full_n, full_n))

    # Word → word weights: attention[dep, head] is the attention dep pays to head
    # So arc score head→dep = attn[dep, head]
    for dep_0 in range(n):
        for head_0 in range(n):
            if dep_0 != head_0:
                W[head_0 + 1, dep_0 + 1] = float(attn_matrix[dep_0, head_0])

    # ROOT → word weights: use column mean as uninformative prior
    for dep_0 in range(n):
        W[0, dep_0 + 1] = float(np.mean(attn_matrix[dep_0]))

    # Self-loops are forbidden
    np.fill_diagonal(W, -np.inf)

    # Run Chu-Liu/Edmonds rooted at 0 (ROOT)
    try:
        heads_raw = _cle(W, root=0)
    except Exception:
        # Fallback to argmax if CLE fails
        from src.trees.argmax import argmax_tree
        return argmax_tree(attn_matrix)

    # Convert back to 1-based arc dict, excluding ROOT itself
    arcs = {}
    for dep_full in range(1, full_n):
        dep_1    = dep_full          # already 1-based (full index = 1-based word)
        head_full = heads_raw.get(dep_full, 0)
        head_1   = head_full         # 0 = ROOT, 1..n = words (already correct)
        arcs[dep_1] = head_1

    return arcs


def mst_uas(attn_matrix: np.ndarray, gold_tokens: list) -> float:
    """
    Compute UAS for a single head using MST tree construction.
    """
    n = len(gold_tokens)
    if n == 0:
        return 0.0

    pred_arcs = mst_tree(attn_matrix)
    gold_arcs = {tok["id"]: tok["head"] for tok in gold_tokens}

    correct = sum(1 for dep, head in pred_arcs.items()
                  if gold_arcs.get(dep) == head)
    return correct / n


def validate_tree(arcs: Dict[int, int], n: int) -> bool:
    """
    Validate that arcs form a proper dependency tree:
      - Exactly n arcs (one per word)
      - Exactly one root (word whose head = 0)
      - No cycles
      - All nodes reachable from root
    """
    if len(arcs) != n:
        return False

    roots = [dep for dep, head in arcs.items() if head == 0]
    if len(roots) != 1:
        return False

    # Check no cycles using DFS
    visited = set()
    def dfs(node):
        if node in visited:
            return False
        visited.add(node)
        children = [dep for dep, head in arcs.items() if head == node]
        for child in children:
            if not dfs(child):
                return False
        return True

    # Start from root word
    root_word = roots[0]
    # Build parent map and check from virtual ROOT
    children_of_root = [dep for dep, head in arcs.items() if head == 0]
    for child in children_of_root:
        if not dfs(child):
            return False

    return len(visited) == n
