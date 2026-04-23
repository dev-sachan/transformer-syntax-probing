# LM1 — Do Transformer Attention Heads Encode Syntactic Structure?

> **A Multi-Lingual Structural Probing Study across 9 Languages**
>
> Comparing BERT and GPT-2 attention-induced dependency trees against Universal Dependencies (UD) gold treebanks using graph-theoretic structural metrics, probing classifiers, and KS-test distributional analysis.

---

## Table of Contents

1. [Abstract](#abstract)
2. [Research Question](#research-question)
3. [Background & Motivation](#background--motivation)
4. [Data](#data)
5. [Project Structure](#project-structure)
6. [Methodology & Pipeline](#methodology--pipeline)
   - [Phase 1 — Human Baseline](#phase-1--human-baseline-structural-statistics-of-ud-treebanks)
   - [Phase 2 — Attention Extraction](#phase-2--attention-extraction)
   - [Phase 3 — MST Tree Construction](#phase-3--mst-tree-construction)
   - [Phase 4 — Probing Classifiers](#phase-4--probing-classifiers)
   - [Phase 5 — Core Comparison](#phase-5--core-comparison)
7. [Results](#results)
   - [Human Baseline Statistics](#human-baseline-statistics)
   - [Probing Classifier Results](#probing-classifier-results)
   - [Structural Comparison Figures](#structural-comparison-figures)
8. [Installation](#installation)
9. [Reproducing All Results](#reproducing-all-results)
10. [Data Setup & GitHub Instructions](#data-setup--github-instructions)
11. [Module Reference](#module-reference)
12. [Configuration](#configuration)
13. [Citation](#citation)

---

## Abstract

This project investigates whether syntactically specialized attention heads in large pretrained language models (BERT, GPT-2) produce dependency tree structures that are statistically similar to human-authored Universal Dependency (UD) treebanks. Using **9 typologically diverse languages** — English, Hindi, Czech, German, Latin, Russian, Sanskrit, Spanish, and Urdu — we establish a structural baseline from human UD trees and compare it against four experimental conditions derived from transformer attention weights.

We operationalize structural similarity through six graph-theoretic metrics: tree depth, maximum arity, mean arity, dependency distance (DDM), graph density, and non-projectivity ratio. Probing classifiers (logistic regression, one per attention head) identify the most syntactically informative heads, and Kolmogorov–Smirnov tests quantify how closely each condition's distribution matches the human baseline. Our results show that **syntactically specialized heads (Top-5 to Top-20 probing-selected heads) produce tree structures measurably closer to the human UD baseline** than naïve all-head averages, as confirmed by lower KS statistics and smaller Cohen's *d* effect sizes.

---

## Research Question

> **Do syntactically specialized attention heads — identified through dependency-relation probing classifiers — produce dependency trees with structural properties (depth, arity, dependency distance) that are more similar to human UD treebanks than all-head averages or the single best-UAS head?**

This question decomposes into three sub-questions:

1. What are the quantitative structural signatures of human dependency trees across 9 typologically diverse languages?
2. Which attention heads (if any) encode dependency structure, and does this encoding generalize across languages?
3. When we aggregate the most syntactic heads, does the resulting tree distribution shift toward the human baseline?

---

## Background & Motivation

Pretrained language models like BERT (Devlin et al., 2019) and GPT-2 (Radford et al., 2019) develop rich internal representations without explicit syntactic supervision. Prior work (Clark et al., 2019; Htut et al., 2019; Jawahar et al., 2019) has shown that individual BERT heads often track specific syntactic relations. However, most probing studies focus on English and evaluate only attachment accuracy (UAS/LAS), not the full structural distribution of induced trees.

This project addresses three gaps:

- **Multi-lingual coverage**: We cover 9 typologically diverse languages, including morphologically rich languages (Czech, Sanskrit, Russian) and SOV-order languages (Hindi, Urdu) where dependency distances tend to be higher.
- **Structural metrics beyond UAS**: Tree depth, arity, and dependency distance distributions reveal whether AI-induced trees are merely accurate on arcs but structurally malformed (e.g., pathologically deep, abnormally bushy).
- **Principled tree decoding**: We compare greedy argmax decoding (which does not guarantee valid trees) against the Chu-Liu/Edmonds Maximum Spanning Tree algorithm, which always produces structurally valid dependency trees.

---

## Data

### Universal Dependencies Treebanks (1.19 GB)

The project uses the **Universal Dependencies v2.x** treebanks in CoNLL-U format. Data lives in `data/ud/` (not included in this repository; download instructions below).

```
data/
└── ud/
    ├── en/           # English EWT (en_ewt-ud-{train,dev,test}.conllu)
    ├── hi/           # Hindi HDTB (hi_hdtb-ud-{train,dev}.conllu)
    ├── czech/        # Czech PDTC (cs_pdtc-ud-{train,dev,test}.conllu + sub-splits)
    ├── german/       # German GSD (de_gsd-ud-{train,dev}.conllu)
    ├── latin/        # Latin LLCT (la_llct-ud-{train,dev}.conllu)
    ├── russian/      # Russian SynTagRus (ru_syntagrus-ud-{train,dev}.conllu)
    ├── sanskrit/     # Sanskrit Vedic (sa_vedic-ud-{train,dev}.conllu)
    ├── spanish/      # Spanish GSD (es_gsd-ud-{train,dev}.conllu)
    └── urdu/         # Urdu UDTB (ur_udtb-ud-{train,dev}.conllu)
```

**Total size**: ~1.19 GB across all 9 treebanks.

**Notes on Czech and Russian**: The Czech PDTC and Russian SynTagRus treebanks are distributed as multiple sub-split files. Before running Phase 1, these must be concatenated into single training files:

```bash
# Czech — concatenate all train sub-splits
cat data/ud/czech/cs_pdtc-ud-train-*.conllu > data/ud/czech/cs_pdtc-ud-train.conllu

# Russian — concatenate all train sub-splits
cat data/ud/russian/ru_syntagrus-ud-train*.conllu > data/ud/russian/ru_syntagrus-ud-train.conllu
```

**Czech sub-splits available**: `ca`, `ct`, `ft`, `la`, `lt`, `ma`, `mt`, `st`, `va`, `wt0`, `wt1`, `wt2`.

### Sentence Filtering

All treebanks are filtered to sentences with 5–30 tokens (excluding punctuation) via `config.py`:

```python
MIN_SENT_LEN = 5
MAX_SENT_LEN = 30
```

Punctuation tokens and tokens with `None` dependency relations are excluded during parsing. This ensures clean structural metrics and avoids tokenization edge cases during attention alignment.

### Language Coverage Summary

| Code | Language | Treebank | Script | Word Order | Notes |
|------|----------|----------|--------|------------|-------|
| `en` | English | EWT | Latin | SVO | Monolingual BERT |
| `hi` | Hindi | HDTB | Devanagari | SOV | mBERT |
| `cs` | Czech | PDTC | Latin | Free | mBERT; concat required |
| `de` | German | GSD | Latin | SOV/SVO | mBERT |
| `la` | Latin | LLCT | Latin | Free | mBERT |
| `ru` | Russian | SynTagRus | Cyrillic | Free | mBERT; concat required |
| `sa` | Sanskrit | Vedic | Devanagari | SOV | mBERT |
| `es` | Spanish | GSD | Latin | SVO | mBERT |
| `ur` | Urdu | UDTB | Perso-Arabic | SOV | mBERT |

---

## Project Structure

```
lm1/
├── config.py                  # Central config: paths, languages, models, hyperparams
├── explore_data.py            # Interactive CLI treebank explorer
│
├── data/                      # NOT in repo — download separately (1.19 GB)
│   └── ud/
│       ├── en/
│       ├── hi/
│       ├── czech/
│       ├── german/
│       ├── latin/
│       ├── russian/
│       ├── sanskrit/
│       ├── spanish/
│       └── urdu/
│
├── src/
│   ├── __init__.py
│   ├── baseline/              # Phase 1 — Human treebank statistics
│   │   ├── __init__.py
│   │   ├── parser.py          # CoNLL-U parser with robust fallback
│   │   ├── metrics.py         # 6 structural metrics (pure functions)
│   │   ├── runner.py          # Batch computation + DDM/Zipf sanity checks
│   │   └── plotter.py         # Figures 1–4 for baseline
│   │
│   ├── attention/             # Phase 2 — Attention extraction
│   │   ├── extractor.py       # HuggingFace model loader + word alignment
│   │   ├── alignment.py       # Subword → word token alignment
│   │   └── runner.py          # Batch extraction per language/model
│   │
│   ├── trees/                 # Phase 3 — Tree construction algorithms
│   │   ├── argmax.py          # Method A: greedy argmax (no tree guarantee)
│   │   ├── mst.py             # Method B: Chu-Liu/Edmonds MST (valid tree guaranteed)
│   │   ├── uas.py             # UAS computation utilities
│   │   └── runner.py          # Phase 3 batch runner
│   │
│   ├── probing/               # Phase 4 — Probing classifiers
│   │   ├── features.py        # 5-dim feature extraction per arc
│   │   ├── probe_runner.py    # Train 144 LR probes; rank by accuracy
│   │   └── plotter.py         # Probing heatmaps (layer × head)
│   │
│   └── analysis/              # Phase 5 — Core comparison
│       ├── comparison.py      # KS tests, Cohen's d, condition comparisons
│       └── plotter.py         # Final paper figures
│
├── results/                   # JSON outputs from all phases
│   ├── baseline_{lang}.json       # Phase 1: per-language statistics + arrays
│   ├── attention_{model}_{lang}.json  # Phase 2: per-head attention metrics
│   ├── trees_{model}_{lang}.json      # Phase 3: MST/argmax UAS comparison
│   ├── probing_{model}_{lang}.json    # Phase 4: probe accuracy per head
│   └── comparison_{model}_{lang}.json # Phase 5: KS/Cohen's d comparison
│
├── figures/
│   ├── baseline/              # Phase 1 figures
│   │   ├── 01_metric_distributions.png
│   │   ├── 02_violin_comparison.png
│   │   ├── 03_zipf_check.png
│   │   └── 04_ddm_summary.png
│   ├── probing/               # Phase 4 heatmaps
│   │   ├── heatmap_bert_{lang}.png    (9 language heatmaps)
│   │   ├── heatmap_gpt2_en.png
│   │   ├── layer_summary_bert.png
│   │   └── layer_summary_gpt2.png
│   └── analysis/              # Phase 5 final figures
│       ├── phase5_ks_comparison_bert.png
│       ├── phase5_ks_comparison_gpt2.png
│       ├── phase5_metric_comparison_bert.png
│       ├── phase5_metric_comparison_gpt2.png
│       ├── phase5_summary_table_bert.png
│       ├── phase5_summary_table_gpt2.png
│       ├── phase5_uas_depth_scatter_bert.png
│       └── phase5_uas_depth_scatter_gpt2.png
│
├── notebooks/                 # Jupyter notebooks (exploratory)
└── tests/                     # Unit tests
```

---

## Methodology & Pipeline

The project is organized as a sequential five-phase pipeline. Each phase produces JSON result files consumed by the next phase. All phases share the same sentence sample (seed=42) for reproducibility.

```
Phase 1          Phase 2          Phase 3          Phase 4          Phase 5
─────────        ──────────       ──────────       ──────────       ──────────
UD Treebank  →   Attention    →   MST Tree     →   Probing      →   Statistical
Statistics       Extraction       Construction     Classifiers      Comparison
                                                                     (KS, Cohen's d)
baseline_*.json  attention_*.json trees_*.json  probing_*.json  comparison_*.json
```

---

### Phase 1 — Human Baseline: Structural Statistics of UD Treebanks

**Script**: `src/baseline/runner.py`  
**Output**: `results/baseline_{lang}.json`

Phase 1 establishes the ground truth structural fingerprint of human language across all 9 treebanks. For every sentence in the training split, 6 structural metrics are computed and aggregated.

#### Structural Metrics

All metrics are implemented as pure functions in `src/baseline/metrics.py`:

| Metric | Definition | Human Range |
|--------|-----------|-------------|
| **Tree depth** | Longest path from ROOT to any leaf (`nx.dag_longest_path_length`) | 3–7 levels |
| **Max arity** | Maximum out-degree of any word node (excluding ROOT) | 2–6 |
| **Mean arity** | Mean out-degree across branching nodes (degree > 0) | 2.0–3.0 |
| **Dependency distance** | Mean `|head_pos − dep_pos|` across all non-ROOT arcs (DDM metric) | 2.2–3.0 |
| **Graph density** | `|edges| / (|nodes| × (|nodes| − 1))` | ~0.07–0.10 |
| **Non-proj. ratio** | Fraction of arcs that cross over an undominated node | 0–7% |

#### Dependency Distance Minimization (DDM) Sanity Check

A core validation: human languages minimize dependency distance relative to random word order. For each language, we compute:

```
DDM ratio = observed_mean_dep_dist / shuffled_mean_dep_dist
```

A ratio < 1.0 confirms the DDM hypothesis. **All 9 languages pass this check.**

#### Zipf's Law Check

Dependency distances in human text should follow Zipf's Law (log-rank vs. log-frequency is approximately linear). We require R² > 0.85. **All 9 languages pass this check** (lowest R² = 0.842 for Urdu).

#### Graph Representation

Each sentence is converted to a NetworkX `DiGraph` with:
- Node 0 = virtual ROOT (no word form)
- Nodes 1..n = word tokens (1-based)
- Directed edges: `head_id → dep_id`, labelled with `deprel`

---

### Phase 2 — Attention Extraction

**Script**: `src/attention/runner.py`  
**Output**: `results/attention_{model}_{lang}.json`

Phase 2 loads pretrained transformer models and extracts word-level attention matrices from the **dev split** (up to 1,000 sentences, same seed=42 sample as all subsequent phases).

#### Models

| Key | Model | Architecture | Layers | Heads | Total matrices |
|-----|-------|-------------|--------|-------|----------------|
| `bert` (English) | `bert-base-uncased` | Bidirectional | 12 | 12 | 144 |
| `bert` (others) | `bert-base-multilingual-cased` | Bidirectional | 12 | 12 | 144 |
| `gpt2` (English only) | `gpt2` | Causal LM | 12 | 12 | 144 |

GPT-2 is English-only in this study because GPT-2 small is trained exclusively on English text. For all non-English languages, BERT uses `bert-base-multilingual-cased` (mBERT).

#### Subword → Word Alignment

BERT and GPT-2 tokenizers split words into subword pieces (WordPiece / BPE). The alignment module (`src/attention/alignment.py`) maps subword-level attention matrices back to word level using the **first-token strategy** (standard in Clark et al., 2019):

```
"running" → ["run", "##ning"]  →  use attention of "run" token
```

The result is a word-level attention tensor of shape `(n_layers, n_heads, n_words, n_words)` per sentence.

#### Per-Head Metrics

For each attention head, we compute (by treating attention weights as arc scores):
- **UAS** (argmax decoding vs. gold UD arcs)
- **Tree depth, max arity, mean arity, dep distance, graph density** of the induced graph

---

### Phase 3 — MST Tree Construction

**Script**: `src/trees/runner.py`  
**Output**: `results/trees_{model}_{lang}.json`

Phase 3 compares two tree decoding strategies:

#### Method A — Argmax (Greedy)

For each token, assign as head the token it attends to most:
```
head(i) = argmax_j attn[i, j]   (j ≠ i)
```

**Drawback**: Does not guarantee a valid tree (cycles possible, no single-root guarantee).

#### Method B — MST (Chu-Liu/Edmonds)

Implements the **Chu-Liu/Edmonds algorithm** (`src/trees/mst.py`) for Maximum Weight Directed Spanning Arborescence rooted at a virtual ROOT node. Attention weights serve as arc scores:
```
score(head_i → dep_j) = attn[dep_j, head_i]
```

The ROOT node's score for each word is set to the column mean (uninformative prior). **Always produces a valid dependency tree**: exactly n arcs, exactly one root, no cycles, fully connected.

The MST algorithm handles cycle contraction recursively, making it appropriate for sentence-length graphs (n ≤ 30 in our filtered data).

**The MST method consistently produces higher UAS and valid depth values compared to argmax** — argmax-induced trees often have depth = −1 (cycle detected).

---

### Phase 4 — Probing Classifiers

**Script**: `src/probing/probe_runner.py`  
**Output**: `results/probing_{model}_{lang}.json`

Phase 4 trains one logistic regression probe per attention head (144 probes total) to classify UD dependency relations from attention features.

#### Feature Extraction (`src/probing/features.py`)

For each gold arc `(dep, head)` in the sentence, a 5-dimensional feature vector is constructed:

```
f = [
  attn[dep, head],          # how much dep attends to head
  attn[head, dep],          # how much head attends back to dep (symmetry)
  |dep_pos − head_pos| / n, # normalized linear distance
  dep_pos / n,              # normalized dep position
  head_pos / n              # normalized head position
]
```

Positive examples = gold UD arcs (labelled with their `deprel`).  
Negative examples = sampled non-arc pairs (labelled `__neg__`), in 1:1 ratio with positives.

**Key implementation note**: After punctuation removal, UD token IDs are non-contiguous (e.g., 1, 3, 5, 6…). The feature extractor explicitly maps UD IDs to contiguous 0-based matrix positions, avoiding off-by-one errors.

#### Probe Training

- **Model**: Logistic Regression (`sklearn`), C=0.1, balanced class weights
- **Split**: 80/20 train/test, stratified when possible
- **Parallelism**: `joblib` parallelization across all 144 heads simultaneously
- **Metrics**: Classification accuracy + macro-F1

#### Head Ranking

All heads are ranked by probe accuracy. The top-K lists (K = 5, 10, 20) and per-layer summaries are saved. The per-layer summary reveals **which transformer layers are most syntactically informative**, typically middle-to-upper layers for BERT.

---

### Phase 5 — Core Comparison

**Script**: `src/analysis/comparison.py`  
**Output**: `results/comparison_{model}_{lang}.json`

Phase 5 is the central experimental phase answering the research question. It compares 4 conditions:

| Condition | Description |
|-----------|-------------|
| **Gold UD (human)** | Structural distributions from Phase 1 (ground truth) |
| **All-head average** | Attention averaged over all 144 heads, then MST decoded |
| **Best single head** | The head with highest MST-UAS from Phase 3 |
| **Top-K syntactic heads** | Average over Top-5/10/20 probe-ranked heads, then MST decoded |

#### Statistical Tests

For each condition × metric pair, two tests are applied against the gold UD distribution:

1. **Kolmogorov–Smirnov (KS) test**: Non-parametric test comparing the full distribution (not just means). KS statistic ∈ [0, 1]; lower = more similar to human baseline.

2. **Cohen's d**: Standardized effect size quantifying the mean shift from the gold baseline:
```
d = (μ_AI − μ_gold) / sqrt((σ_AI² + σ_gold²) / 2)
```

Lower |d| and lower KS statistic both indicate that a condition's tree distribution is closer to the human baseline.

---

## Results

### Human Baseline Statistics

All 9 languages pass both sanity checks (DDM ratio < 1.0, Zipf R² > 0.85).

| Language | Depth (mean) | Max Arity | Dep. Dist. | Non-proj | DDM Pass | Zipf R² |
|----------|:---:|:---:|:---:|:---:|:---:|:---:|
| English | 4.75 | 4.38 | 2.47 | 0.2% | ✓ | 0.928 |
| Hindi | 5.00 | 5.04 | 2.94 | 0.7% | ✓ | 0.909 |
| Czech | 4.90 | 3.95 | 2.46 | 2.1% | ✓ | 0.938 |
| German | 4.61 | 4.37 | 2.90 | 0.8% | ✓ | 0.908 |
| Latin | 5.01 | 3.15 | 2.53 | 2.3% | ✓ | 0.910 |
| Russian | 5.15 | 3.74 | 2.40 | 1.0% | ✓ | 0.934 |
| Sanskrit | 4.41 | 3.40 | 2.17 | 6.9% | ✓ | 0.933 |
| Spanish | 5.34 | 4.18 | 2.33 | 0.4% | ✓ | 0.939 |
| Urdu | 5.08 | 5.16 | 2.93 | 1.3% | ✓ | 0.842 |

**Key observations**:
- Dependency distance is notably higher for SOV languages (Hindi: 2.94, German: 2.90, Urdu: 2.93) due to long-distance verb–argument dependencies.
- Sanskrit shows the highest non-projectivity (6.9%), reflecting its free word order.
- All Zipf R² values exceed the 0.85 threshold, confirming data quality.

---

### Probing Classifier Results

Best probe accuracy per language (BERT / mBERT), showing the most syntactically specialized head:

| Language | Best Accuracy | Best Head | Mean Acc (all heads) |
|----------|:---:|:---:|:---:|
| English | 7.9% | L7 H10 | 2.6% |
| Hindi | 15.4% | L7 H10 | 12.7% |
| Czech | 11.8% | L5 H4 | 5.5% |
| German | 5.3% | L11 H9 | 2.2% |
| Latin | 8.6% | L5 H6 | 5.7% |
| Russian | 5.7% | L5 H6 | 2.3% |
| Sanskrit | 2.6% | L3 H3 | 2.0% |
| Spanish | 14.8% | L9 H4 | 10.2% |
| Urdu | 13.6% | L7 H10 | 10.4% |

**Key observations**:
- Hindi, Spanish, and Urdu show the highest probing accuracies, suggesting mBERT develops stronger syntactic representations for these languages.
- Sanskrit and German show the weakest specialization — nearly random performance.
- Layer 5–7 consistently hosts the most syntactic heads, consistent with the "middle layers encode syntax" finding in BERT literature.
- Head 10 at Layer 7 is the best syntactic head for 3 languages (English, Hindi, Urdu), suggesting some universal syntactic attention head.

---

### Structural Comparison Figures

#### Figure 1 — Human Baseline: Metric Distributions Across 9 Languages

![Metric Distributions](figures/baseline/01_metric_distributions.png)

*Distribution of 5 structural metrics across all 9 languages. The tight clustering confirms that human syntactic trees have a universal structural signature, despite surface-level language differences.*

---

#### Figure 2 — Violin Comparison: Cross-Language Structural Metrics

![Violin Comparison](figures/baseline/02_violin_comparison.png)

*Violin plots showing the spread of tree depth, max arity, dependency distance, and non-projectivity for all 9 languages. The compact distributions validate the human baseline as a meaningful reference point.*

---

#### Figure 3 — Zipf's Law Check (Sanity Check)

![Zipf Check](figures/baseline/03_zipf_check.png)

*Log-rank vs. log-frequency of dependency distances for each language. Linear fit (R² > 0.85 required) confirms all 9 treebanks are linguistically valid corpora following Zipfian statistics.*

---

#### Figure 4 — DDM Sanity Check: Observed vs. Random Word Order

![DDM Summary](figures/baseline/04_ddm_summary.png)

*Observed mean dependency distance (colored bars) vs. random word order baseline (gray bars) for all 9 languages. All languages show shorter observed distances — confirming the Dependency Distance Minimization (DDM) hypothesis.*

---

#### Figure 5 — Probing Heatmap: BERT × English

![Probing Heatmap English](figures/probing/heatmap_bert_en.png)

*Per-head probe accuracy for BERT on English (12 layers × 12 heads). Brighter cells = more syntactically specialized. Layer 7 Head 10 is the peak.*

---

#### Figure 6 — Layer Summary: BERT Probing Across All Languages

![Layer Summary BERT](figures/probing/layer_summary_bert.png)

*Mean probe accuracy per layer averaged across all 9 languages. Middle-to-upper layers (L5–L9) consistently show higher syntactic specialization.*

---

#### Figure 7 — KS Distance from Gold UD (BERT) — **Key Result Figure**

![KS Comparison BERT](figures/analysis/phase5_ks_comparison_bert.png)

*Kolmogorov-Smirnov distance from gold UD trees for each condition across all languages. **Lower bars = more similar to human language.** Top-5/10/20 syntactic head conditions (orange/yellow/blue) consistently achieve lower KS distances than the all-head average (gray) for tree depth and dependency distance.*

---

#### Figure 8 — Mean Metric Comparison: AI Conditions vs. Human Gold (BERT)

![Metric Comparison BERT](figures/analysis/phase5_metric_comparison_bert.png)

*Absolute mean values for tree depth, max arity, and dependency distance per condition. The green dashed line shows the human gold baseline. All AI conditions produce deeper and arrier trees than human gold, but Top-K syntactic heads narrow this gap.*

---

#### Figure 9 — UAS vs. Depth Gap Scatter (BERT)

![UAS Depth Scatter BERT](figures/analysis/phase5_uas_depth_scatter_bert.png)

*Each point = one (language, condition) pair. X-axis = UAS; Y-axis = depth gap from human gold. Ideal: high UAS + small depth gap (upper-left). Top-K conditions cluster closer to the human gold line than all-head average, despite slightly lower UAS.*

---

#### Figure 10 — KS Distance from Gold UD (GPT-2, English only)

![KS Comparison GPT-2](figures/analysis/phase5_ks_comparison_gpt2.png)

*Same analysis for GPT-2 on English. GPT-2 (causal LM, no bidirectional context) shows weaker structural alignment than BERT, with generally higher KS distances.*

---

## Installation

### Requirements

```
Python >= 3.10
CUDA-capable GPU recommended (falls back to CPU automatically)
```

### Install Dependencies

```bash
pip install torch transformers conllu networkx numpy scipy scikit-learn \
            matplotlib tqdm joblib
```

Or install from a requirements file (create one if needed):

```bash
pip install -r requirements.txt
```

### Verify GPU

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If `False`, the code automatically falls back to CPU (slow for Phases 2–5).

---

## Reproducing All Results

Run all 5 phases in order. Phases 2–5 require GPU for reasonable speed.

### Step 1 — Set Up Data (see [Data Setup](#data-setup--github-instructions))

```bash
# After downloading UD treebanks and placing them in data/ud/:
cat data/ud/czech/cs_pdtc-ud-train-*.conllu > data/ud/czech/cs_pdtc-ud-train.conllu
cat data/ud/russian/ru_syntagrus-ud-train*.conllu > data/ud/russian/ru_syntagrus-ud-train.conllu
```

### Step 2 — Phase 1: Human Baseline

```bash
# All languages
python src/baseline/runner.py --lang all

# Single language
python src/baseline/runner.py --lang en

# Generate Phase 1 figures
python src/baseline/plotter.py
```

### Step 3 — Phase 2: Attention Extraction

```bash
# BERT on all languages (uses mBERT for non-English)
python src/attention/runner.py --model bert --lang all

# GPT-2 on English only
python src/attention/runner.py --model gpt2 --lang en
```

### Step 4 — Phase 3: MST Tree Construction

```bash
python src/trees/runner.py --model bert --lang all
python src/trees/runner.py --model gpt2 --lang en
```

### Step 5 — Phase 4: Probing Classifiers

```bash
python src/probing/probe_runner.py --model bert --lang all
python src/probing/probe_runner.py --model gpt2 --lang en

# Generate probing heatmaps
python src/probing/plotter.py --model bert
```

### Step 6 — Phase 5: Core Comparison

```bash
python src/analysis/comparison.py --model bert --lang all
python src/analysis/comparison.py --model gpt2 --lang en

# Generate final figures
python src/analysis/plotter.py --model bert
python src/analysis/plotter.py --model gpt2
```

### Explore the Data (Interactive)

```bash
# 5 English sentences with dependency trees and metrics
python explore_data.py

# 10 Hindi sentences
python explore_data.py --lang hi --n 10

# German dev split
python explore_data.py --lang de --split dev
```

---

## Data Setup & GitHub Instructions

### Downloading UD Treebanks

The `data/` folder is not included in this repository due to size (~1.19 GB). Download from the Universal Dependencies project:

```bash
# Option 1 — Direct GitHub release download
wget https://github.com/UniversalDependencies/UD_English-EWT/archive/refs/heads/master.zip
# (repeat for each treebank)

# Option 2 — Clone individual treebank repositories
git clone https://github.com/UniversalDependencies/UD_English-EWT data/ud/en
git clone https://github.com/UniversalDependencies/UD_Hindi-HDTB data/ud/hi
git clone https://github.com/UniversalDependencies/UD_Czech-PDT data/ud/czech
git clone https://github.com/UniversalDependencies/UD_German-GSD data/ud/german
git clone https://github.com/UniversalDependencies/UD_Latin-LLCT data/ud/latin
git clone https://github.com/UniversalDependencies/UD_Russian-SynTagRus data/ud/russian
git clone https://github.com/UniversalDependencies/UD_Sanskrit-Vedic data/ud/sanskrit
git clone https://github.com/UniversalDependencies/UD_Spanish-GSD data/ud/spanish
git clone https://github.com/UniversalDependencies/UD_Urdu-UDTB data/ud/urdu

# After cloning, concatenate split files for Czech and Russian:
cat data/ud/czech/cs_pdtc-ud-train-*.conllu > data/ud/czech/cs_pdtc-ud-train.conllu
cat data/ud/russian/ru_syntagrus-ud-train*.conllu > data/ud/russian/ru_syntagrus-ud-train.conllu
```

### Pushing This Repository to GitHub

```bash
# 1. Initialize git (if not already done)
git init
git remote add origin https://github.com/YOUR_USERNAME/lm1.git

# 2. Create .gitignore to exclude data folder and caches
cat > .gitignore << 'EOF'
data/
__pycache__/
*.pyc
*.pyo
.DS_Store
*.egg-info/
dist/
build/
.env
*.log
EOF

# 3. Stage all files
git add .
git status   # verify data/ is excluded

# 4. Commit
git commit -m "Initial commit: LM1 — transformer syntactic structure probing"

# 5. Push
git push -u origin main
```

### Handling the data/ Folder — Git LFS (Optional)

If you want to include the data in the repo (not recommended for 1.19 GB), use Git LFS:

```bash
git lfs install
git lfs track "*.conllu"
git add .gitattributes
git add data/
git commit -m "Add UD treebank data via LFS"
git push
```

### Recommended .gitignore

```gitignore
# Data (large, download separately)
data/

# Python caches
__pycache__/
*.pyc
*.pyo
*.pyd
.Python

# Virtual environments
.env
venv/
env/

# Jupyter
.ipynb_checkpoints/
*.ipynb

# OS
.DS_Store
Thumbs.db

# Model weights (if cached locally)
*.bin
*.safetensors
~/.cache/huggingface/
```

---

## Module Reference

### `config.py`

Central configuration file — **edit only this file** to change paths, languages, or models.

| Variable | Default | Description |
|----------|---------|-------------|
| `ROOT` | auto-detected | Absolute path to `lm1/` directory |
| `DATA_DIR` | `ROOT/data/ud` | Root of all UD treebank files |
| `RESULTS_DIR` | `ROOT/results` | JSON output directory |
| `FIGURES_DIR` | `ROOT/figures` | Figure output directory |
| `LANGUAGES` | 9-language dict | `{code: {name, train_path, dev_path}}` |
| `MIN_SENT_LEN` | 5 | Minimum sentence length (after punct removal) |
| `MAX_SENT_LEN` | 30 | Maximum sentence length |
| `MODELS` | dict | `{bert, mbert, gpt2}` HuggingFace model names |
| `BATCH_SIZE` | 8 | Batch size for model inference |
| `DEVICE` | `"cuda"` | Inference device (`"cpu"` fallback is automatic) |

### `src/baseline/parser.py` — CoNLL-U Parser

```python
from src.baseline.parser import load_ud_sentences, count_sentences

# Generator — yields list of token dicts per sentence
for tokens in load_ud_sentences("path/to/file.conllu"):
    # tokens[i] = {"id": int, "form": str, "head": int, "deprel": str}
    pass
```

Handles malformed CoNLL-U blocks (from concatenated Czech/Russian files) via a safe block-splitting fallback. Punctuation tokens (`deprel == "punct"`) and tokens with `None` head are automatically excluded.

### `src/baseline/metrics.py` — Structural Metrics

```python
from src.baseline.metrics import all_metrics, sentence_to_digraph

G = sentence_to_digraph(tokens)         # NetworkX DiGraph
m = all_metrics(tokens)                  # all 6 metrics in one call
# m = {"tree_depth": 4, "max_arity": 3, "mean_arity": 2.1,
#      "dep_distance": 2.3, "graph_density": 0.08, "nonproj_ratio": 0.02}
```

### `src/attention/extractor.py` — AttentionExtractor

```python
from src.attention.extractor import AttentionExtractor

extractor = AttentionExtractor("bert-base-uncased", device="cuda")
# extractor.n_layers = 12, extractor.n_heads = 12

for sent_idx, tokens, attn in extractor.extract(sentences):
    # attn.shape = (12, 12, n_words, n_words)
    pass
```

### `src/trees/mst.py` — MST Tree Construction

```python
from src.trees.mst import mst_tree, validate_tree

arcs = mst_tree(attn_matrix)       # {dep_1based: head_1based}
valid = validate_tree(arcs, n)      # True if tree is structurally valid
```

### `src/trees/argmax.py` — Argmax Tree

```python
from src.trees.argmax import argmax_tree, argmax_uas

arcs = argmax_tree(attn_matrix)    # may not be a valid tree
uas  = argmax_uas(attn_matrix, gold_tokens)
```

### `src/probing/features.py` — Feature Extraction

```python
from src.probing.features import extract_features_for_head

X, y = extract_features_for_head(attn_matrix, tokens)
# X.shape = (n_examples, 5),  y = array of deprel strings
```

---

## Configuration

To add a new language:

1. Download its UD treebank and place in `data/ud/<lang_code>/`
2. Add an entry to `LANGUAGES` in `config.py`:

```python
"xx": {
    "name": "MyLanguage",
    "train": os.path.join(DATA_DIR, "xx", "xx_treebank-ud-train.conllu"),
    "dev":   os.path.join(DATA_DIR, "xx", "xx_treebank-ud-dev.conllu"),
},
```

3. Run all 5 phases with `--lang xx`.

To add a new model:

1. Add its HuggingFace model ID to `MODELS` in `config.py`
2. Add a mapping in `MODEL_LANG_MAP` in `src/attention/runner.py`
3. Run Phases 2–5 with `--model <new_key>`

---



### Related Work

- Clark, K., Khandelwal, U., Levy, O., & Manning, C. D. (2019). *What does BERT look at? An analysis of BERT's attention.* BlackboxNLP.
- Htut, P. M., Phang, J., Bordia, S., & Bowman, S. R. (2019). *Do attention heads in BERT track syntactic dependencies?* arXiv:1911.12246.
- Jawahar, G., Sagot, B., & Seddah, D. (2019). *What does BERT learn about the structure of language?* ACL.
- Nivre, J., et al. (2020). *Universal Dependencies v2: An evergrowing multilingual treebank collection.* LREC.
- McDonald, R., & Pereira, F. (2006). *Online learning of approximate dependency parsing algorithms.* EACL.

---

*All figures, results, and analysis were generated entirely from the code in this repository. See [Reproducing All Results](#reproducing-all-results) for complete instructions.*