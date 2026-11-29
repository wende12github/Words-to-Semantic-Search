import json
import time
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    TOP_K, TOP_K_EVAL, RESULTS_DIR, CHARTS_DIR,
    PREDICTIONS_PATH, COMPARISON_TABLE_PATH,
)
from src.data_loader import load_corpus, load_queries, get_doc_texts, get_doc_ids
from src.tfidf_search import TFIDFSearch
from src.semantic_search import SemanticSearch
from src.improved_search import HybridSearch
from src.metrics import hit_rate_at_k, mrr_at_k


def run_system(system_name: str, search_fn, queries, top_k: int = TOP_K_EVAL):

    per_query = []
    all_retrieved_ids = []
    total_latency = 0.0

    for q in queries:
        results, latency = search_fn(q["query"])
        # Trim to top_k if the system returns more
        results = results[:top_k]
        total_latency += latency

        retrieved_ids = [r["doc_id"] for r in results]
        all_retrieved_ids.append(retrieved_ids)

        per_query.append({
            "query_id": q["query_id"],
            "query": q["query"],
            "category": q["category"],
            "relevant_doc_ids": q["relevant_doc_ids"],
            "system": system_name,
            "top_k_results": results,
            "latency_ms": round(latency * 1000, 3),
        })

    return per_query, all_retrieved_ids, total_latency


def compute_metrics_by_category(queries, all_retrieved_ids, k=TOP_K):
    """Compute Hit Rate@k and MRR@k overall and broken down by query category."""
    all_relevant = [q["relevant_doc_ids"] for q in queries]

    overall = {
        "category": "Overall",
        "n_queries": len(queries),
        "hit_rate_at_3": round(hit_rate_at_k(all_retrieved_ids, all_relevant, k) * 100, 1),
        "mrr_at_3": round(mrr_at_k(all_retrieved_ids, all_relevant, k), 4),
    }

    # Group by category
    category_groups = defaultdict(lambda: {"retrieved": [], "relevant": []})
    for q, ret_ids in zip(queries, all_retrieved_ids):
        cat = q["category"]
        category_groups[cat]["retrieved"].append(ret_ids)
        category_groups[cat]["relevant"].append(q["relevant_doc_ids"])

    by_cat = []
    for cat in sorted(category_groups.keys()):
        g = category_groups[cat]
        by_cat.append({
            "category": cat,
            "n_queries": len(g["retrieved"]),
            "hit_rate_at_3": round(hit_rate_at_k(g["retrieved"], g["relevant"], k) * 100, 1),
            "mrr_at_3": round(mrr_at_k(g["retrieved"], g["relevant"], k), 4),
        })

    return overall, by_cat


def plot_comparison(results_summary: list[dict], save_dir: Path = CHARTS_DIR):
    """Generate bar charts comparing systems."""
    save_dir.mkdir(parents=True, exist_ok=True)

    systems = [r["system"] for r in results_summary]
    hit_rates = [r["hit_rate_at_3"] for r in results_summary]
    mrrs = [r["mrr_at_3"] for r in results_summary]
    latencies = [r["avg_latency_ms"] for r in results_summary]

    # Chart 1: Hit Rate@3 and MRR@3 side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = ["#4285F4", "#EA4335", "#34A853", "#FBBC05"]

    axes[0].bar(systems, hit_rates, color=colors[:len(systems)], edgecolor="black", linewidth=0.5)
    axes[0].set_ylabel("Hit Rate@3 (%)")
    axes[0].set_title("Hit Rate@3 Comparison")
    axes[0].set_ylim(0, 105)
    for i, v in enumerate(hit_rates):
        axes[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")

    axes[1].bar(systems, mrrs, color=colors[:len(systems)], edgecolor="black", linewidth=0.5)
    axes[1].set_ylabel("MRR@3")
    axes[1].set_title("MRR@3 Comparison")
    axes[1].set_ylim(0, 1.1)
    for i, v in enumerate(mrrs):
        axes[1].text(i, v + 0.02, f"{v:.4f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_dir / "metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Chart 2: Average query latency
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(systems, latencies, color=colors[:len(systems)], edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Avg Query Latency (ms)")
    ax.set_title("Query Latency Comparison")
    for i, v in enumerate(latencies):
        ax.text(i, v + max(latencies) * 0.02, f"{v:.1f}ms", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_dir / "latency_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Chart 3: Hit Rate@3 & MRR@3 by Query Category
    categories = [c["category"] for c in results_summary[0]["by_category"]]
    x = np.arange(len(categories))
    width = 0.2

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for idx, r in enumerate(results_summary):
        cat_map = {c["category"]: c for c in r["by_category"]}
        hits = [cat_map[c]["hit_rate_at_3"] for c in categories]
        mrr_vals = [cat_map[c]["mrr_at_3"] for c in categories]
        offset = (idx - (len(results_summary) - 1) / 2) * width

        axes[0].bar(x + offset, hits, width, label=r["system"], color=colors[idx], edgecolor="black", linewidth=0.4)
        axes[1].bar(x + offset, mrr_vals, width, label=r["system"], color=colors[idx], edgecolor="black", linewidth=0.4)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, rotation=12, ha="right")
    axes[0].set_ylabel("Hit Rate@3 (%)")
    axes[0].set_title("Hit Rate@3 by Query Category")
    axes[0].set_ylim(0, 112)
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, rotation=12, ha="right")
    axes[1].set_ylabel("MRR@3")
    axes[1].set_title("MRR@3 by Query Category")
    axes[1].set_ylim(0, 1.15)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_dir / "category_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  Charts saved to {save_dir}/")


def main():
    print("=" * 70)
    print("Words-to-Semantic-Search — Full Evaluation Pipeline")
    print("=" * 70)

    # Load data
    print("\n Loading corpus and queries...")
    corpus = load_corpus()
    queries = load_queries()
    doc_texts = get_doc_texts(corpus)
    doc_ids = get_doc_ids(corpus)
    print(f"  Corpus: {len(corpus)} documents")
    print(f"  Queries: {len(queries)} test queries")

    # Print corpus stats
    word_counts = [len(t.split()) for t in doc_texts]
    print(f"  Doc word counts: min={min(word_counts)}, median={int(np.median(word_counts))}, max={max(word_counts)}")

    # Index
    print("\n Indexing documents...")
    tfidf_engine = TFIDFSearch()
    tfidf_idx_time = tfidf_engine.index(doc_texts, doc_ids)
    print(f"  TF-IDF indexing: {tfidf_idx_time*1000:.1f} ms")

    semantic_engine = SemanticSearch()
    sem_idx_time = semantic_engine.index(doc_texts, doc_ids)
    print(f"  Semantic indexing: {sem_idx_time*1000:.1f} ms")

    hybrid_engine = HybridSearch(tfidf_engine, semantic_engine)

    # Run all systems
    print("\n Running retrieval systems...")

    systems = {
        "TF-IDF": lambda q: tfidf_engine.search(q, top_k=TOP_K_EVAL),
        "Semantic": lambda q: semantic_engine.search(q, top_k=TOP_K_EVAL),
        "Hybrid-RRF": lambda q: hybrid_engine.search_rrf(q, top_k=TOP_K_EVAL),
        "Hybrid-Linear": lambda q: hybrid_engine.search_linear(q, top_k=TOP_K_EVAL),
    }

    all_per_query = []
    results_summary = []

    for sys_name, search_fn in systems.items():
        pq, all_ret, total_lat = run_system(sys_name, search_fn, queries, TOP_K_EVAL)
        all_per_query.extend(pq)

        overall, by_cat = compute_metrics_by_category(queries, all_ret, k=TOP_K)
        avg_latency = (total_lat / len(queries)) * 1000  # ms

        results_summary.append({
            "system": sys_name,
            "hit_rate_at_3": overall["hit_rate_at_3"],
            "mrr_at_3": overall["mrr_at_3"],
            "avg_latency_ms": round(avg_latency, 2),
            "by_category": by_cat,
        })

        print(f"  {sys_name:20s}  Hit Rate@3={overall['hit_rate_at_3']:5.1f}%  "
              f"MRR@3={overall['mrr_at_3']:.4f}  Avg Latency={avg_latency:.1f}ms")

    # Comparison table
    print("\n Saving comparison table...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Overall table
    df = pd.DataFrame([
        {
            "System": r["system"],
            "Hit Rate@3 (%)": r["hit_rate_at_3"],
            "MRR@3": r["mrr_at_3"],
            "Avg Latency (ms)": r["avg_latency_ms"],
        }
        for r in results_summary
    ])
    df.to_csv(COMPARISON_TABLE_PATH, index=False)
    print(f"  Saved: {COMPARISON_TABLE_PATH}")
    print()
    print(df.to_string(index=False))

    # Per-category table
    cat_rows = []
    print("\n  Per-Category Breakdown")
    for r in results_summary:
        print(f"\n  {r['system']}:")
        for cat in r["by_category"]:
            print(f"    {cat['category']:30s}  n={cat['n_queries']}  "
                  f"Hit@3={cat['hit_rate_at_3']:5.1f}%  MRR@3={cat['mrr_at_3']:.4f}")
            cat_rows.append({
                "System": r["system"],
                "Category": cat["category"],
                "Queries": cat["n_queries"],
                "Hit Rate@3 (%)": cat["hit_rate_at_3"],
                "MRR@3": cat["mrr_at_3"],
            })
    pd.DataFrame(cat_rows).to_csv(RESULTS_DIR / "category_breakdown.csv", index=False)

    # Detailed predictions
    print(f"\n Saving detailed predictions...")
    with open(PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_per_query, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {PREDICTIONS_PATH}")

    # Charts
    print("\n Generating charts...")
    plot_comparison(results_summary)

    print("\n" + "=" * 70)
    print("Evaluation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
