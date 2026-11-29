from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

CORPUS_PATH = DATA_DIR / "corpus.json"
QUERIES_PATH = DATA_DIR / "queries.json"
PREDICTIONS_PATH = RESULTS_DIR / "detailed_predictions.json"
COMPARISON_TABLE_PATH = RESULTS_DIR / "comparison_table.csv"

# Model
SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Retrieval
TOP_K = 3      # Number of documents to retrieve
TOP_K_EVAL = 5      # Retrieve top-5 internally so we can inspect near-misses

# Hybrid Search
RRF_K = 60     # Reciprocal Rank Fusion constant (Cormack et al., 2009)
HYBRID_ALPHA = 0.5   # Linear fusion weight: alpha * semantic + (1-alpha) * tfidf

# Reproducibility
RANDOM_SEED = 42
