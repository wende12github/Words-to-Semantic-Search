# Words-to-Semantic-Search

Comparative implementation and evaluation of **Keyword-Based Search (TF-IDF + Cosine Similarity)**, **Dense Semantic Search (`all-MiniLM-L6-v2`)**, and **Hybrid Retrieval (RRF & Min-Max Linear Fusion)** on a curated **30-document SciFact subset** across **10 stratified queries** using **Hit Rate@3** and **MRR@3**.

---

## Project Structure

```text
Words-to-Semantic-Search/
├── data/
│   ├── corpus.json                    # Frozen 30 short SciFact abstracts
│   └── queries.json                   # Frozen 10 queries across 3 categories
├── scripts/
│   └── prepare_scifact.py             # Reproducible SciFact curation script
├── src/
│   ├── config.py                      # Paths, model name, hyperparameters
│   ├── data_loader.py                 # JSON loading & schema validation
│   ├── tfidf_search.py                # Baseline A: TF-IDF + scratch cosine similarity
│   ├── semantic_search.py             # Baseline B: all-MiniLM-L6-v2 + scratch cosine similarity
│   ├── similarity.py                  # From-scratch cosine similarity (dot product / L2 norms)
│   ├── improved_search.py             # Task 5: Hybrid-RRF & Hybrid-Linear
│   ├── metrics.py                     # Hit Rate@k and MRR@k
│   └── evaluate.py                    # End-to-end benchmark & chart generator
├── tests/
│   ├── test_metrics.py                # Unit tests for Hit Rate@k and MRR@k
│   └── test_search.py                 # Tests for data integrity, TF-IDF & Hybrid
├── notebooks/
│   └── exploration_and_demo.ipynb     # Interactive walkthrough notebook
├── results/
│   ├── comparison_table.csv           # Overall metrics table
│   ├── category_breakdown.csv         # Per-category metrics table
│   ├── detailed_predictions.json      # Full per-query top-5 outputs & scores
│   └── charts/
│       ├── metrics_comparison.png
│       ├── category_comparison.png
│       └── latency_comparison.png
├── REPORT.md                          # Complete evaluation & failure analysis report
├── SLIDES_OUTLINE.md                  # 10–15 minute presentation outline
├── requirements.txt                   # Pinned Python dependencies
└── README.md
```

---

## Setup Instructions

### 1. Prerequisites
- Python **3.12+**
- `uv` (recommended) or standard `venv` + `pip`

### 2. Create Environment & Install Dependencies

Using `uv` (CPU-only PyTorch recommended on machines without an NVIDIA GPU):

```bash
cd Words-to-Semantic-Search
uv venv .venv --python 3.12
source .venv/bin/activate

# Optional: install CPU-only PyTorch wheel first to save ~2 GB disk space
uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install project dependencies
uv pip install -r requirements.txt
```

Or using standard `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** On the first run of `src.evaluate`, `sentence-transformers` downloads `sentence-transformers/all-MiniLM-L6-v2` (~91 MB) from Hugging Face Hub and caches it locally. Subsequent runs can execute completely offline with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

---

## Reproducing Results

### 1. Run Unit Tests (27 tests)

```bash
python -m pytest tests/ -v
```

### 2. Run Full Evaluation Pipeline

```bash
python -m src.evaluate
```

This command indexes the 30 frozen SciFact abstracts in `data/corpus.json`, evaluates all 4 retrieval configurations on the 10 pre-registered queries in `data/queries.json`, prints overall and per-category tables, and regenerates:
- `results/comparison_table.csv`
- `results/category_breakdown.csv`
- `results/detailed_predictions.json`
- `results/charts/metrics_comparison.png`, `category_comparison.png`, `latency_comparison.png`

### 3. (Optional) Regenerate the Frozen SciFact Subset

`data/corpus.json` and `data/queries.json` are already frozen in Git for deterministic reproduction. To inspect or regenerate the subset from BEIR SciFact:

```bash
python scripts/prepare_scifact.py
```

---

## Summary of Results

Evaluated on 30 SciFact abstracts and 10 queries (`3 exact_keyword`, `4 semantic_paraphrase`, `3 terminology_ambiguous`):

| System | Hit Rate@3 (%) | MRR@3 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| **TF-IDF** | 50.0% | 0.5000 | 1.54 |
| **Semantic (`all-MiniLM-L6-v2`)** | **80.0%** | **0.8000** | 18.25 |
| **Hybrid-RRF ($k=60$)** | **80.0%** | 0.6167 | 22.45 |
| **Hybrid-Linear ($\alpha=0.5$)** | **80.0%** | 0.6000 | 22.80 |

Key finding: **Hybrid retrieval lifted `terminology_ambiguous` Hit Rate@3 from 33.3% (Semantic) and 66.7% (TF-IDF) to 100.0%**, but equal-weight fusion degraded `semantic_paraphrase` from 100.0% to 50.0% due to min-max noise amplification and unweighted rank dilution on zero-overlap queries. See [REPORT.md](REPORT.md) for the complete analysis.
