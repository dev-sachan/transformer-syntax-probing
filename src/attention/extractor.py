"""
src/attention/extractor.py

AttentionExtractor: loads a pretrained model and extracts word-level
attention matrices for a list of token sentences.

Supports:
  - bert-base-uncased          (English BERT, bidirectional)
  - bert-base-multilingual-cased  (mBERT, for Hindi + others)
  - gpt2                       (GPT-2 small, causal/left-to-right)

Usage:
    extractor = AttentionExtractor("bert-base-uncased", device="cuda")
    for sent_id, attn in extractor.extract(sentences):
        # attn shape: (n_layers, n_heads, n_words, n_words)
        ...
"""

import os, sys
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import MAX_SENT_LEN
from src.attention.alignment import get_word_ids, align_attention, validate_attention


class AttentionExtractor:
    """
    Loads a HuggingFace model and extracts word-aligned attention matrices.

    Key design decisions:
      - Processes ONE sentence at a time (no batching) → avoids GPU OOM
      - Uses torch.no_grad() throughout → no gradient memory
      - Immediately discards the raw tensor after alignment
      - fp16 on CUDA for speed (halves memory, no accuracy impact for inference)
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        alignment: str = "first_token",
        fp16: bool = True,
    ):
        self.model_name = model_name
        self.device     = device if torch.cuda.is_available() else "cpu"
        self.alignment  = alignment
        self.is_gpt2    = "gpt2" in model_name.lower()

        print(f"\n  [Extractor] Loading {model_name}")
        print(f"  [Extractor] Device : {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model     = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
            attn_implementation="eager",   # needed to get attention weights
        )

        # GPT-2 has no pad token — use EOS as pad
        if self.is_gpt2 and self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # fp16 on GPU for 2x speed
        if self.device == "cuda" and fp16:
            self.model = self.model.half()

        self.model.to(self.device)
        self.model.eval()

        # Store model shape info
        cfg = self.model.config
        self.n_layers = cfg.num_hidden_layers
        self.n_heads  = cfg.num_attention_heads
        print(f"  [Extractor] Layers : {self.n_layers}  |  Heads : {self.n_heads}")
        print(f"  [Extractor] Total attention matrices per sentence: "
              f"{self.n_layers * self.n_heads}")

    @torch.no_grad()
    def _forward(self, encoding):
        """Run one forward pass and return raw attention tensor."""
        inputs = {k: v.to(self.device) for k, v in encoding.items()
                  if k != "offset_mapping"}
        outputs = self.model(**inputs, output_attentions=True)

        # outputs.attentions: tuple of (1, n_heads, seq_len, seq_len) per layer
        # Stack → (n_layers, n_heads, seq_len, seq_len), move to CPU
        attn = torch.stack(outputs.attentions)   # (n_layers, 1, n_heads, seq, seq)
        attn = attn.squeeze(1)                   # (n_layers, n_heads, seq, seq)
        return attn.float().cpu().numpy()        # always fp32 on CPU

    def extract_one(self, words: list):
        """
        Extract word-level attention for a single sentence.

        Args:
            words: list of word strings e.g. ["The", "cat", "sat"]

        Returns:
            aligned_attn : np.ndarray shape (n_layers, n_heads, n_words, n_words)
                           or None if sentence should be skipped (tokenization issue)
        """
        if len(words) > MAX_SENT_LEN:
            return None

        try:
            encoding, word_ids, first_idx, all_idx = get_word_ids(
                self.tokenizer, words)
        except Exception:
            return None

        # Skip if tokenizer produced more tokens than the model can handle
        seq_len = encoding["input_ids"].shape[1]
        max_pos = getattr(self.model.config, "max_position_embeddings", 512)
        if seq_len > max_pos:
            return None

        try:
            raw_attn = self._forward(encoding)  # (n_layers, n_heads, seq, seq)
        except Exception as e:
            print(f"  [Extractor] Forward pass error: {e}")
            return None

        # Validate attention (rows should sum to 1)
        if not validate_attention(raw_attn):
            return None

        # Align to word level
        aligned = align_attention(
            raw_attn, first_idx, all_idx,
            n_words=len(words),
            strategy=self.alignment,
        )

        # Free GPU cache
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return aligned  # (n_layers, n_heads, n_words, n_words)

    def extract(self, sentences: list, desc: str = "Extracting"):
        """
        Generator over a list of sentences.

        Yields:
            (sent_idx, words, aligned_attn)
            sent_idx    : int, index in the input list
            words       : list of word strings
            aligned_attn: np.ndarray (n_layers, n_heads, n_words, n_words)

        Skips sentences where extraction fails (logs a skip count at end).
        """
        skipped = 0
        for i, tokens in enumerate(tqdm(sentences, desc=f"  {desc}", unit="sent")):
            words = [t["form"] for t in tokens]
            attn  = self.extract_one(words)
            if attn is None:
                skipped += 1
                continue
            yield i, tokens, attn

        if skipped > 0:
            print(f"  [Extractor] Skipped {skipped} sentences "
                  f"(tokenization/length issues)")
