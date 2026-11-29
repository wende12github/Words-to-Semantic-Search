# Semantic Search Evaluation Report (SciFact Subset)

**Repository:** `Words-to-Semantic-Search`  
**Task:** Comparative implementation and evaluation of Keyword-Based Search (TF-IDF), Dense Semantic Search (`all-MiniLM-L6-v2`), Failure Analysis, and Hybrid Search Improvement.

---

## 1. Dataset Description (Task 1 & Query Design)

### 1.1 Document Collection (`data/corpus.json`)
We curated a **30-document subset** from the **BEIR SciFact** corpus (peer-reviewed biomedical titles and abstracts). Each document is indexed identically across all systems using `f"{title}. {text}"`.

- **Collection size:** 30 documents (`doc_01` – `doc_30`)
- **Text length (indexed `title + text`):**
  - Words: `min = 84`, `median = 144`, `max = 188`
  - Abstract body only: `min = 77`, `median = 134`, `max = 173`
  - WordPiece tokens (`all-MiniLM-L6-v2` tokenizer): `min = 133`, `median = 256`, `max = 364` (14 of 30 documents exceed the 256-token sequence limit and are truncated at the tail by the encoder)
- **Curation design:** Rather than sampling 30 unrelated papers, `scripts/prepare_scifact.py` paired 10 anchor abstracts (linked to distinct SciFact claims) with 20 short biomedical abstracts sharing overlapping domain vocabulary (e.g., *cancer, tumor, cell, gene, expression, receptor, DNA/RNA*). This creates realistic topic-cluster distractors.

### 1.2 Test Queries & Pre-Registration (`data/queries.json`)
We selected **10 distinct-target SciFact queries**, frozen prior to running any retrieval evaluation, stratified into the three required query categories based strictly on lexical overlap and biomedical notation:

| Category | Count | Selection Criterion | Example Query |
| :--- | :---: | :--- | :--- |
| `exact_keyword` | 3 | $\ge 4$ shared content words (`ov = 9–10`) | *"In breast cancer, the loss of myoepithelial cells promotes the transition of ductal carcinoma in situ to invasive carcinoma."* (`q_02`) |
| `semantic_paraphrase` | 4 | $\le 1$ shared content word (`ov = 0` for all 4) | *"0-dimensional biomaterials lack inductive properties."* (`q_04`) |
| `terminology_ambiguous` | 3 | Specialized acronyms/symbols/hyphens (`ov = 1`) | *"Decrease of p62 in prostate tumor stroma results in defective autophagy."* (`q_09`) |

---

## 2. Implemented Retrieval Systems (Task 2)

1. **Baseline A — Keyword-Based Search (`src/tfidf_search.py`):**
   - `TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 1), sublinear_tf=True, norm="l2")` + `cosine_similarity`.
   - Indexing latency: **40.6 ms**; average query latency: **1.54 ms** on CPU.
2. **Baseline B — Semantic Search (`src/semantic_search.py`):**
   - Pretrained bi-encoder `sentence-transformers/all-MiniLM-L6-v2` (384-dim embeddings, max 256 WordPiece tokens, L2-normalized with `normalize_embeddings=True`).
   - Query-document similarity computed via normalized dot product (`query_emb @ doc_embeddings.T`).
   - Indexing latency: **1,201.4 ms** (offline encoding); average query latency: **18.25 ms** on CPU.

---

## 3. Evaluation Results (Task 3)

### 3.1 Overall Comparison

| System | Hit Rate@3 (%) | MRR@3 | Avg Query Latency (ms) |
| :--- | :---: | :---: | :---: |
| **TF-IDF** | 50.0% | 0.5000 | **1.54** |
| **Semantic (`all-MiniLM-L6-v2`)** | **80.0%** | **0.8000** | 18.25 |
| **Hybrid-RRF ($k=60$)** | **80.0%** | 0.6167 | 22.45 |
| **Hybrid-Linear ($\alpha=0.5$)** | **80.0%** | 0.6000 | 22.80 |

### 3.2 Breakdown by Query Category

| System | `exact_keyword` ($n=3$) | `semantic_paraphrase` ($n=4$) | `terminology_ambiguous` ($n=3$) |
| :--- | :---: | :---: | :---: |
| **TF-IDF** | **100.0% / 1.0000** | 0.0% / 0.0000 | 66.7% / 0.6667 |
| **Semantic** | **100.0% / 1.0000** | **100.0% / 1.0000** | 33.3% / 0.3333 |
| **Hybrid-RRF** | **100.0% / 1.0000** | 50.0% / 0.1667 | **100.0% / 0.8333** |
| **Hybrid-Linear** | **100.0% / 1.0000** | 50.0% / 0.1667 | **100.0% / 0.7778** |

*(Values shown as `Hit Rate@3 / MRR@3`.)*

### 3.3 Discussion
- **Complementary strengths:** Neither baseline dominates across all categories. On `exact_keyword`, both TF-IDF and Semantic achieve 100% MRR@3. On `semantic_paraphrase` (zero content-word overlap), TF-IDF collapses to **0.0%** while `all-MiniLM-L6-v2` achieves **100.0%**. Conversely, on `terminology_ambiguous`, **TF-IDF (66.7%) outperforms Semantic Search (33.3%)** because rare biomedical identifiers carry high IDF weight even when surrounding organ/disease context differs.
- **Small-sample sensitivity:** With $N=10$ queries, each single query represents a **10.0 percentage point** swing in overall Hit Rate@3, so per-category behavior and concrete score margins are more informative than aggregate numbers alone.

---

## 4. Failure Case Analysis (Task 4)

### Case 1: TF-IDF Complete Vocabulary Mismatch (`q_04`, `semantic_paraphrase`)
- **Query:** `"0-dimensional biomaterials lack inductive properties."`
- **Expected Document:** `doc_27` — *"New opportunities: the use of nanotechnologies to manipulate and track stem cells."*
- **Actual Top-3 (TF-IDF):**
  1. `doc_02` (`0.1470`) — *"Unique response pathways are established by allosteric interactions among nuclear hormone receptors"* (matched only `'properties'`)
  2. `doc_22` (`0.0943`) — *"A three-dimensional cell biology model of human hepatocellular carcinoma in vitro"* (matched only `'dimensional'`)
  3. `doc_03` (`0.0000`) — arbitrary tie-break (no matching terms)
  - *Expected `doc_27` score:* `0.0000` (outside Top-3).
- **Actual Top-1 (Semantic):** `doc_27` (`0.2869`, Rank #1).
- **Root Cause:** TF-IDF operates purely on exact surface tokens (`['biomaterials', 'dimensional', 'inductive', 'lack', 'properties']`). None appear verbatim in `doc_27`, which instead discusses *"nanotechnologies"*, *"magnetic nanoparticles"*, *"carbon nanotubes"*, and *"engineered nanometer-scale scaffolds"*. Worse, `'dimensional'` matched `"3-D"` / `"three-dimensional"` in an unrelated liver cancer spheroid paper (`doc_22`).
- **Suggested Solution:** Dense semantic embeddings (which connect *"0-dimensional biomaterials"* to *"nanoparticles"* / *"nanotechnologies"*) or domain synonym/ontology expansion (e.g., MeSH/UMLS query expansion).

### Case 2: Semantic Search Context Drift on a Rare Identifier (`q_09`, `terminology_ambiguous`)
- **Query:** `"Decrease of p62 in prostate tumor stroma results in defective autophagy."`
- **Expected Document:** `doc_04` — *"p62/SQSTM1 by Binding to Vitamin D Receptor Inhibits Hepatic Stellate Cell Activity, Fibrosis, and Liver Cancer."*
- **Actual Top-3 (Semantic):**
  1. `doc_14` (`0.3446`) — *"Paraneoplastic thrombocytosis: the secrets of tumor self-promotion."*
  2. `doc_26` (`0.3218`) — (unrelated cancer/tumor distractor)
  3. `doc_13` (`0.3185`) — (unrelated cancer/tumor distractor)
  - *Expected `doc_04`:* Outside Top-4 (`rank > 4`).
- **Actual Top-1 (TF-IDF):** `doc_04` (`0.1326`, Rank #1) — driven by the rare token `'p62'`.
- **Root Cause:** A general-domain bi-encoder (`all-MiniLM-L6-v2`) compresses an entire abstract into 384 dimensions and prioritizes broad topical framing (*prostate tumor*, *cancer*, *autophagy*). Because `doc_04` frames `p62/SQSTM1` around *hepatic stellate cells, liver fibrosis, and HCC* (different organ context, no mention of *prostate* or *autophagy*), its dense vector sits further from the query than generic tumor papers. In contrast, TF-IDF treats `p62` as a high-IDF anchor token and puts `doc_04` at #1.
- **Suggested Solution:** Hybrid retrieval combining sparse exact-token matching with dense semantics, or a domain-specific biomedical encoder (e.g., SPECTER2 / BioLinkBERT) paired with a Cross-Encoder reranker.

### Case 3: Both Baselines Miss Top-3 (`q_10`, `terminology_ambiguous`)
- **Query:** `"Pro-inflammatory cytokines are up repressed during tumor development."`
- **Expected Document:** `doc_14` — *"Paraneoplastic thrombocytosis: the secrets of tumor self-promotion."*
- **Actual Results:**
  - **TF-IDF:** `doc_14` ranked **#4** (`0.0673`), beaten by `doc_01` (`0.2278`, matching `['development', 'tumor']`), `doc_15` (`0.0926`), and `doc_16` (`0.0720`).
  - **Semantic:** `doc_14` ranked **#4** (`0.4208`), beaten by `doc_08` (`0.5328`, inflammasome/IL-1$\beta$/tumor immunity), `doc_09` (`0.4661`), and `doc_01` (`0.4580`).
  - **Hybrid-RRF:** `doc_14` jumped to **Rank #2** (`0.0312`); **Hybrid-Linear:** **Rank #3** (`0.5436`).
- **Root Cause & Solution:** Neither retriever placed `doc_14` in Top-3 alone—TF-IDF over-weighted common words like `development` and `tumor` in `doc_01`, while Semantic over-weighted explicit cytokine (`IL-1β`) terminology in `doc_08`. However, `doc_14` sat consistently at #4 in *both* systems while their #2/#3 distractors disagreed, allowing Hybrid fusion to lift `doc_14` into Top-3.

---

## 5. Improvement Investigation: Hybrid Search (Task 5)

### 5.1 Design & Motivation
Motivated by Cases 1–3, where TF-IDF and Semantic Search exhibited complementary failures, we implemented **Hybrid Search** (`src/improved_search.py`) using two standard fusion methods without tuning weights on the 10-query test set:
1. **Hybrid-RRF:** Reciprocal Rank Fusion ($k=60$), excluding zero-score TF-IDF documents so unmatched docs receive no lexical rank boost.
2. **Hybrid-Linear:** Min-max normalized linear score fusion with a fixed equal prior $\alpha = 0.5$:
   $$\text{Score}(d) = 0.5 \cdot \tilde{s}_{\text{sem}}(d) + 0.5 \cdot \tilde{s}_{\text{tfidf}}(d)$$

### 5.2 Did It Help? (Honest Outcome & Trade-Off Analysis)
- **Where Hybrid Helped:** On `terminology_ambiguous`, **Hit Rate@3 jumped from 33.3% (Semantic) and 66.7% (TF-IDF) to 100.0%** in both Hybrid-RRF (`MRR@3 = 0.8333`) and Hybrid-Linear (`MRR@3 = 0.7778`), rescuing both `q_09` (Rank #1) and `q_10` (Rank #2/#3).
- **Where Hybrid Regressed:** Overall Hit Rate@3 stayed tied with Semantic at **80.0%**, while overall **MRR@3 dropped from 0.8000 (Semantic) to 0.6167 (Hybrid-RRF) and 0.6000 (Hybrid-Linear)**. All regressions occurred on `semantic_paraphrase` (`q_04`–`q_07`), where Hit Rate@3 dropped from 100.0% to 50.0% and MRR@3 dropped from 1.0000 to 0.1667.
- **Why the Regression Happened (Key Diagnostic Insight):**
  1. **Min-Max Noise Amplification (`Hybrid-Linear`):** On `q_07`, Semantic correctly placed `doc_06` at Rank #1 (`0.3836`), while TF-IDF gave `doc_06` `0.0000` and gave distractor `doc_02` a weak accidental score of `0.0619` (from `'binding'` and `'non'`, out of query max `0.0697`). Min-max normalization stretched `0.0619` up to `0.888`, allowing a noise match to beat the #1 Semantic result!
  2. **Unweighted Rank Dilution (`Hybrid-RRF`):** RRF ignores raw score confidence. A weak 1-word TF-IDF rank #1 (`score = 0.0697`) received the exact same `1/61` vote as Semantic's rank #1, allowing two-way ties on distractors to outrank true paraphrase targets.
- **Observed Trade-Offs:**
  - **Latency:** Average query time rose modestly from `1.54 ms` (TF-IDF) / `18.25 ms` (Semantic) to `22.45–22.80 ms` (still well under real-time thresholds on CPU).
  - **Calibration sensitivity:** Equal-weight fusion assumes both retrievers produce informative rankings on every query; when one retriever emits low-confidence noise, uncalibrated fusion hurts precision.

---

## 6. Conclusions & Future Work

1. **Dense semantic retrieval (`all-MiniLM-L6-v2`) strongly outperforms TF-IDF overall** (`80.0%` vs `50.0%` Hit Rate@3; `0.8000` vs `0.5000` MRR@3) and completely solves zero-overlap paraphrase queries (`100%` vs `0%`).
2. **TF-IDF remains indispensable for rare scientific symbols** (such as `p62` in `q_09`), beating the general-domain bi-encoder on `terminology_ambiguous` (`66.7%` vs `33.3%`).
3. **Naive equal-weight Hybrid Search is a double-edged sword:** It achieved `100.0%` Hit Rate@3 on `terminology_ambiguous` (and rescued `q_10`, which both baselines missed), but degraded zero-overlap paraphrases via min-max stretching and rank dilution.
4. **Next Steps:**
   - Add a **lexical confidence gate** (only apply TF-IDF fusion when raw TF-IDF cosine $\ge 0.15$) or use **BM25 + Semantic two-stage Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
   - Chunk abstracts exceeding 256 WordPiece tokens (affecting 14/30 docs here) to avoid tail truncation.
   - Scale evaluation to the full 5,183-document SciFact corpus (~300 queries) for statistically robust benchmarking.
