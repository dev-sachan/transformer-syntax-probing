"""
src/attention/alignment.py

Handles the subword → word alignment problem.

BERT and GPT-2 tokenizers split words into subword pieces:
  "running" → ["run", "##ning"]       (BERT)
  "running" → ["run", "ning"]         (GPT-2)

UD trees operate at the word level. So after extracting attention
matrices of shape (n_layers, n_heads, n_subwords, n_subwords),
we need to collapse them back to (n_layers, n_heads, n_words, n_words).

Two strategies implemented:
  - first_token  : use only the first subword of each word (standard in literature)
  - mean_pool    : average across all subwords of each word

Default: first_token (faster, standard in Clark et al. 2019)
"""

import numpy as np
from typing import List, Optional


def get_word_ids(tokenizer, words: List[str]):
    """
    Tokenize a list of words and return:
      - encoding  : the tokenizer output (input_ids, attention_mask etc.)
      - word_ids  : list mapping each subword token → word index (None for special tokens)
      - first_idx : list of first subword index for each word
      - all_idx   : list of all subword indices for each word (for mean-pooling)

    word_ids follows the HuggingFace convention:
      [None, 0, 0, 1, 2, 2, None]
       CLS  run ##ning cat run ##ning SEP
    """
    # Join words back to string — tokenizer will re-split
    text = " ".join(words)
    encoding = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=False,
        add_special_tokens=True,
    )

    # word_ids() maps each token position → word index (None for CLS/SEP/PAD)
    word_ids = encoding.word_ids(batch_index=0)

    n_words = len(words)
    first_idx = {}   # word_idx → first subword position
    all_idx   = {}   # word_idx → list of all subword positions

    for pos, wid in enumerate(word_ids):
        if wid is None:
            continue
        if wid not in first_idx:
            first_idx[wid] = pos
            all_idx[wid]   = [pos]
        else:
            all_idx[wid].append(pos)

    return encoding, word_ids, first_idx, all_idx


def align_attention(
    attn: np.ndarray,
    first_idx: dict,
    all_idx: dict,
    n_words: int,
    strategy: str = "first_token",
) -> np.ndarray:
    """
    Collapse attention from subword space to word space.

    Args:
        attn      : shape (n_layers, n_heads, n_subwords, n_subwords)
        first_idx : {word_idx: first_subword_pos}
        all_idx   : {word_idx: [all_subword_positions]}
        n_words   : number of words in the sentence
        strategy  : "first_token" or "mean_pool"

    Returns:
        aligned : shape (n_layers, n_heads, n_words, n_words)

    Note: rows are the attending token (query), cols are attended-to (key).
    After alignment, aligned[l, h, i, j] = how much word i attends to word j.
    """
    n_layers, n_heads, n_sub, _ = attn.shape

    if strategy == "first_token":
        indices = [first_idx[w] for w in range(n_words) if w in first_idx]
        if len(indices) != n_words:
            # Some words have no subword mapping — truncation happened
            # Return None to signal this sentence should be skipped
            return None
        idx = np.array(indices)
        # Slice rows (query) and cols (key) to word-level positions
        aligned = attn[:, :, idx, :][:, :, :, idx]

    elif strategy == "mean_pool":
        aligned = np.zeros((n_layers, n_heads, n_words, n_words))
        for i in range(n_words):
            if i not in all_idx:
                return None
            rows_i = all_idx[i]
            for j in range(n_words):
                if j not in all_idx:
                    return None
                cols_j = all_idx[j]
                # Mean over all subword pairs
                block = attn[:, :, rows_i, :][:, :, :, cols_j]
                aligned[:, :, i, j] = block.mean(axis=(-2, -1))
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'first_token' or 'mean_pool'.")

    return aligned  # shape: (n_layers, n_heads, n_words, n_words)


def validate_attention(attn: np.ndarray, tol: float = 0.05) -> bool:
    """
    Sanity checks on a raw (subword-level) attention tensor.

    Checks:
      1. Rows should sum to ~1.0 (softmax property)
      2. No NaN or Inf values
      3. All values in [0, 1]

    Returns True if all checks pass.
    """
    if np.any(np.isnan(attn)) or np.any(np.isinf(attn)):
        return False
    if np.any(attn < -tol) or np.any(attn > 1 + tol):
        return False
    row_sums = attn.sum(axis=-1)
    if np.any(np.abs(row_sums - 1.0) > tol):
        return False
    return True
