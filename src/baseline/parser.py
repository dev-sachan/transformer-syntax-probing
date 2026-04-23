"""
src/baseline/parser.py

Reads a .conllu UD treebank file and yields clean sentences.
Handles malformed lines from concatenated files (Czech, Russian) gracefully.
"""

import os, sys
import conllu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import MIN_SENT_LEN, MAX_SENT_LEN


def _process_sent(sent):
    tokens = []
    for tok in sent:
        if not isinstance(tok["id"], int):
            continue
        if tok["deprel"] in ("punct", None) or tok["head"] is None:
            continue
        tokens.append({
            "id":     tok["id"],
            "form":   tok["form"],
            "head":   tok["head"],
            "deprel": tok["deprel"],
        })
    return tokens


def load_ud_sentences(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n  [parser] File not found: {path}\n"
            f"  Download from https://github.com/UniversalDependencies\n"
            f"  and place at the path shown above.\n"
        )

    # Try fast path first
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for sent in conllu.parse_incr(fh):
                tokens = _process_sent(sent)
                if MIN_SENT_LEN <= len(tokens) <= MAX_SENT_LEN:
                    yield tokens
        return
    except Exception:
        pass

    # Safe path — manual block splitting, skips bad blocks
    with open(path, "r", encoding="utf-8") as fh:
        block = []
        for raw_line in fh:
            if raw_line.strip() == "":
                if block:
                    try:
                        for sent in conllu.parse("".join(block)):
                            tokens = _process_sent(sent)
                            if MIN_SENT_LEN <= len(tokens) <= MAX_SENT_LEN:
                                yield tokens
                    except Exception:
                        pass
                    block = []
            else:
                block.append(raw_line)

        if block:
            try:
                for sent in conllu.parse("".join(block)):
                    tokens = _process_sent(sent)
                    if MIN_SENT_LEN <= len(tokens) <= MAX_SENT_LEN:
                        yield tokens
            except Exception:
                pass


def count_sentences(path: str) -> int:
    return sum(1 for _ in load_ud_sentences(path))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        print("Usage: python parser.py path/to/file.conllu")
        sys.exit(1)
    sents = list(load_ud_sentences(path))
    print(f"\nLoaded {len(sents):,} sentences from {path}")
    print(f"\nFirst sentence ({len(sents[0])} tokens):")
    print(f"  {'ID':>3}  {'WORD':<16} {'HEAD':>4}  DEPREL")
    for tok in sents[0]:
        print(f"  {tok['id']:>3}  {tok['form']:<16} {tok['head']:>4}  {tok['deprel']}")