"""
src/probing/features.py

Extracts features for probing classifiers from attention matrices.

For each (head_token, dep_token) pair in a sentence, we extract:
  - attn[dep, head]     : how much dep attends to head
  - attn[head, dep]     : how much head attends to dep (symmetry)
  - |dep_pos - head_pos|: linear distance between the two tokens
  - dep_pos / (n-1)     : normalized dep position
  - head_pos / (n-1)    : normalized head position

The label is the UD dependency relation (nsubj, obj, det, etc.)

We build:
  - Positive examples : actual gold UD arcs
  - Negative examples : sampled non-arcs (same count as positives)
"""

import numpy as np
from typing import List, Tuple, Dict
from collections import defaultdict


FEATURE_DIM = 5  # number of features per (dep, head) pair


def extract_features_for_head(
    attn_matrix: np.ndarray,
    tokens: list,
    neg_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract (X, y) for a single attention head on a single sentence.

    KEY FIX: After punctuation removal, UD token IDs are non-contiguous
    (e.g. 1,3,5,6,8...). The attention matrix is 0-indexed contiguously
    (0,1,2,3,4...). We must map UD IDs -> contiguous positions explicitly.

    Args:
        attn_matrix : shape (n_words, n_words) — 0-indexed contiguous
        tokens      : list of token dicts with 'id', 'head', 'deprel'
        neg_ratio   : ratio of negative to positive examples
        seed        : random seed for negative sampling

    Returns:
        X : shape (n_examples, FEATURE_DIM)
        y : shape (n_examples,) — deprel label strings
    """
    n = len(tokens)
    if n < 2:
        return np.empty((0, FEATURE_DIM)), np.empty(0, dtype=object)

    rng = np.random.RandomState(seed)

    # Map original UD token IDs -> contiguous 0-based matrix positions
    # e.g. tokens with ids [1,3,5,6,8] -> positions [0,1,2,3,4]
    id_to_pos = {tok["id"]: i for i, tok in enumerate(tokens)}

    # Build gold arc set using contiguous matrix positions
    gold_arcs   = set()
    gold_labels = {}
    for tok in tokens:
        dep_pos = id_to_pos[tok["id"]]
        # head=0 means ROOT — skip (ROOT has no matrix position)
        if tok["head"] == 0 or tok["head"] not in id_to_pos:
            continue
        head_pos = id_to_pos[tok["head"]]
        gold_arcs.add((dep_pos, head_pos))
        gold_labels[(dep_pos, head_pos)] = tok["deprel"]

    if not gold_arcs:
        return np.empty((0, FEATURE_DIM)), np.empty(0, dtype=object)

    # Positive examples — gold arcs
    X_pos, y_pos = [], []
    for (dep_pos, head_pos), label in gold_labels.items():
        feat = _make_feature(attn_matrix, dep_pos, head_pos, n)
        X_pos.append(feat)
        y_pos.append(label)

    # Negative examples — sampled non-arc pairs
    all_pairs = [(i, j) for i in range(n) for j in range(n)
                 if i != j and (i, j) not in gold_arcs]
    n_neg = min(int(len(gold_arcs) * neg_ratio), len(all_pairs))
    neg_idx = rng.choice(len(all_pairs), size=n_neg, replace=False)
    X_neg, y_neg = [], []
    for idx in neg_idx:
        dep_pos, head_pos = all_pairs[idx]
        feat = _make_feature(attn_matrix, dep_pos, head_pos, n)
        X_neg.append(feat)
        y_neg.append("__neg__")

    X = np.array(X_pos + X_neg, dtype=np.float32)
    y = np.array(y_pos + y_neg, dtype=object)
    return X, y


def _make_feature(attn: np.ndarray, dep_pos: int, head_pos: int, n: int) -> np.ndarray:
    """Build the 5-dim feature vector for a (dep, head) pair."""
    a_dh = float(attn[dep_pos, head_pos])           # dep attends to head
    a_hd = float(attn[head_pos, dep_pos])           # head attends to dep
    dist = abs(dep_pos - head_pos) / max(n - 1, 1) # normalised distance
    pos_dep  = dep_pos  / max(n - 1, 1)            # normalised dep position
    pos_head = head_pos / max(n - 1, 1)            # normalised head position
    return np.array([a_dh, a_hd, dist, pos_dep, pos_head], dtype=np.float32)


def build_probe_dataset(
    attn_tensor: np.ndarray,
    sentences: list,
    layer: int,
    head: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build full (X, y) dataset for one (layer, head) across all sentences.
    """
    X_all, y_all = [], []
    for sent_attn, tokens in zip(attn_tensor, sentences):
        mat = sent_attn[layer, head]
        X, y = extract_features_for_head(mat, tokens)
        if len(X) > 0:
            X_all.append(X)
            y_all.append(y)

    if not X_all:
        return np.empty((0, FEATURE_DIM)), np.empty(0, dtype=object)

    return np.vstack(X_all), np.concatenate(y_all)