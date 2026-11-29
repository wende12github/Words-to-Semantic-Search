import json
from pathlib import Path
from typing import Any

from src.config import CORPUS_PATH, QUERIES_PATH


def load_corpus(path: Path = CORPUS_PATH) -> list[dict[str, Any]]:
    # Load the document corpus from JSON.

    # Each document must have: doc_id, title, text. Returns list of document dicts.
    
    with open(path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Validate required fields
    required = {"doc_id", "title", "text"}
    for doc in corpus:
        missing = required - doc.keys()
        if missing:
            raise ValueError(f"Document {doc.get('doc_id', '?')} missing fields: {missing}")

    return corpus


def load_queries(path: Path = QUERIES_PATH) -> list[dict[str, Any]]:
    # Load the test queries from JSON.

    # Each query must have: query_id, query, category, relevant_doc_ids. Returns list of query dicts.
    
    with open(path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    required = {"query_id", "query", "category", "relevant_doc_ids"}
    for q in queries:
        missing = required - q.keys()
        if missing:
            raise ValueError(f"Query {q.get('query_id', '?')} missing fields: {missing}")
        if not q["relevant_doc_ids"]:
            raise ValueError(f"Query {q['query_id']} has empty relevant_doc_ids")

    return queries


def get_doc_texts(corpus: list[dict]) -> list[str]:
    """Build the indexed text representation for each document.

    Concatenates title and body so both TF-IDF and semantic search
    operate on the identical input text.
    """
    return [f"{doc['title']}. {doc['text']}" for doc in corpus]


def get_doc_ids(corpus: list[dict]) -> list[str]:
    # Return ordered list of document IDs matching the text index.
    return [doc["doc_id"] for doc in corpus]
