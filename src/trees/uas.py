"""
src/trees/uas.py

UAS (Unlabeled Attachment Score) computation utilities.

UAS = |correct arcs| / |total tokens|

An arc (dep_i → head_j) is correct if the predicted head of token i
matches the gold head in the UD tree. We do NOT require matching
relation labels (that would be LAS — Labeled Attachment Score).
"""

import numpy as np
from typing import Dict, List


def uas_score(pred_arcs: Dict[int, int], gold_tokens: list) -> float:
    """
    Compute UAS between predicted arcs and gold UD tokens.

    Args:
        pred_arcs   : {dep_id (1-based) -> head_id (1-based, 0=ROOT)}
        gold_tokens : list of token dicts with 'id' and 'head' keys

    Returns:
        uas : float in [0, 1]
    """
    n = len(gold_tokens)
    if n == 0:
        return 0.0

    gold_arcs = {tok["id"]: tok["head"] for tok in gold_tokens}
    correct   = sum(1 for dep, head in pred_arcs.items()
                    if gold_arcs.get(dep) == head)
    return correct / n


def batch_uas(
    attn_tensor: np.ndarray,
    gold_tokens: list,
    method: str = "mst",
) -> np.ndarray:
    """
    Compute UAS for all heads in an attention tensor.

    Args:
        attn_tensor : shape (n_layers, n_heads, n_words, n_words)
        gold_tokens : list of token dicts
        method      : "mst" or "argmax"

    Returns:
        uas_matrix : shape (n_layers, n_heads)
    """
    if method == "mst":
        from src.trees.mst import mst_tree as build_tree
    else:
        from src.trees.argmax import argmax_tree as build_tree

    n_layers, n_heads = attn_tensor.shape[:2]
    uas_matrix = np.zeros((n_layers, n_heads))

    for l in range(n_layers):
        for h in range(n_heads):
            arcs = build_tree(attn_tensor[l, h])
            uas_matrix[l, h] = uas_score(arcs, gold_tokens)

    return uas_matrix
