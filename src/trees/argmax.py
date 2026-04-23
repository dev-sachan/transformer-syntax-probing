"""
src/trees/argmax.py

Method A — Argmax tree construction.

For each token i, its syntactic head = the token it attends to most.
Simple, fast, but does NOT guarantee a valid tree (may have cycles).

Used as a baseline comparison against MST.
"""

import numpy as np
from typing import List, Dict


def argmax_tree(attn_matrix: np.ndarray) -> Dict[int, int]:
    """
    Build a dependency graph using argmax over attention rows.

    Args:
        attn_matrix : shape (n_words, n_words)
                      attn_matrix[i, j] = how much word i attends to word j
                      Words are 0-indexed here.

    Returns:
        arcs : dict  {dep_idx (1-based) -> head_idx (1-based, 0=ROOT)}

    Note: self-attention (diagonal) is zeroed before argmax.
          If argmax points to self, we assign ROOT (0) as fallback.
    """
    n = attn_matrix.shape[0]
    mat = attn_matrix.copy().astype(float)

    # Zero diagonal — a word shouldn't point to itself
    np.fill_diagonal(mat, 0.0)

    arcs = {}
    for dep_0 in range(n):
        head_0 = int(np.argmax(mat[dep_0]))
        dep_1  = dep_0 + 1
        head_1 = head_0 + 1
        # If still pointing to self after zeroing diagonal, assign ROOT
        if head_1 == dep_1:
            head_1 = 0
        arcs[dep_1] = head_1

    return arcs


def argmax_uas(attn_matrix: np.ndarray, gold_tokens: list) -> float:
    """
    Compute UAS for a single head using argmax tree construction.

    Args:
        attn_matrix : (n_words, n_words)
        gold_tokens : list of token dicts with 'id' and 'head' keys

    Returns:
        uas : float in [0, 1]
    """
    n = len(gold_tokens)
    if n == 0:
        return 0.0

    pred_arcs = argmax_tree(attn_matrix)
    gold_arcs = {tok["id"]: tok["head"] for tok in gold_tokens}

    correct = sum(1 for dep, head in pred_arcs.items()
                  if gold_arcs.get(dep) == head)
    return correct / n
