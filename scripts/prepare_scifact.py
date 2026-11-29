import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    import urllib.request
    HAS_REQUESTS = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SCIFACT_ZIP = CACHE_DIR / "scifact.zip"
SCIFACT_DIR = CACHE_DIR / "scifact"

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "of",
    "to", "and", "or", "for", "that", "this", "it", "by", "with",
    "from", "at", "as", "not", "be", "has", "have", "had", "do", "does",
    "did", "will", "can", "may", "no", "than", "into", "between", "during",
    "through", "after", "before", "under", "over", "such", "their", "its",
}

DOMAIN_KEYWORDS = {
    "cell", "cells", "tumor", "cancer", "gene", "genes", "expression",
    "immune", "dna", "rna", "mirna", "mirnas", "stem", "protein",
    "signaling", "receptor", "receptors", "t", "diabetes", "mice",
}


def content_tokens(text: str) -> set[str]:
    # tokens = set()
    # current_token = []

    # for char in text.lower() + " ":
    #     if char.isalnum():  # ("a" <= ch <= "z") or ("0" <= ch <= "9")
    #         current_token.append(char)
    #     else:
    #         if current_token:
    #             token = "".join(current_token)
    #             current_token = []

    #             if len(token) >= 2 and token not in STOP_WORDS:
    #                 tokens.add(token)

    # return tokens
    return set(re.findall(r"\b[a-z0-9]{2,}\b", text.lower())) - STOP_WORDS


def download_scifact() -> None:
    """Download and extract the SciFact dataset from BEIR."""

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if SCIFACT_DIR.exists() and (SCIFACT_DIR / "corpus.jsonl").exists():
        print("  SciFact already downloaded and extracted.")
        return

    if not SCIFACT_ZIP.exists():
        print("  Downloading SciFact from BEIR...")
        if HAS_REQUESTS:
            resp = requests.get(SCIFACT_URL, stream=True, timeout=60)
            resp.raise_for_status()
            with open(SCIFACT_ZIP, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
        else:
            urllib.request.urlretrieve(SCIFACT_URL, SCIFACT_ZIP)
        print(f"  Saved to {SCIFACT_ZIP}")

    with zipfile.ZipFile(SCIFACT_ZIP, "r") as zf:
        zf.extractall(CACHE_DIR)
    print("  Extracted to", SCIFACT_DIR)


def load_scifact() -> tuple[dict, dict, dict]:
    """Load corpus, queries, and merged test + train qrels from BEIR SciFact."""

    corpus = {}
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            corpus[doc["_id"]] = {
                "scifact_id": doc["_id"],
                "title": doc.get("title", "").strip(),
                "text": doc.get("text", "").strip(),
            }

    queries = {}
    with open(SCIFACT_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            queries[q["_id"]] = q["text"].strip()

    qrels: dict[str, list[str]] = defaultdict(list)
    for split in ["test", "train"]:
        qrel_path = SCIFACT_DIR / "qrels" / f"{split}.tsv"
        if not qrel_path.exists():
            continue
        
        with open(qrel_path, "r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f):
                line = raw_line.strip().replace("\r", "")
                if not line or (line_num == 0 and line.startswith("query-id")):
                    continue

                parts = line.split("\t")
                if len(parts) >= 3 and int(parts[2]) > 0:
                    if parts[1] not in qrels[parts[0]]:
                        qrels[parts[0]].append(parts[1])

    return corpus, queries, qrels


def has_technical_notation(text: str) -> bool:
    """Detect biomedical acronyms, alphanumeric gene/receptor symbols, or hyphens."""
    return bool(
        re.search(r"\b[A-Z]{2,}[0-9]*\b", text)
        or re.search(r"\b[A-Za-z]+\d+[A-Za-z]*\b", text)
        or re.search(r"[A-Za-z]+-[A-Za-z0-9]+", text)
    )


def curate_subset(corpus: dict, queries: dict, qrels: dict) -> tuple[list[dict], list[dict]]:   #qrels: Query Relevance Judgments.
    # Gather single-doc short candidates (<= 175 words) sorted deterministically by word count then ID
    candidates = []

    for qid in sorted(qrels.keys(), key=lambda x: int(x) if x.isdigit() else x):
        dids = [d for d in qrels[qid] if d in corpus and corpus[d]["title"] and corpus[d]["text"]]

        if len(dids) != 1:
            continue
        did = dids[0]
        doc = corpus[did]
        wc = len(doc["text"].split())
        if wc > 175:
            continue

        q_text = queries[qid]
        d_full = f"{doc['title']} {doc['text']}"
        q_tok = content_tokens(q_text)
        d_tok = content_tokens(d_full)
        overlap = len(q_tok & d_tok)

        candidates.append({
            "qid": qid,
            "did": did,
            "query": q_text,
            "doc": doc,
            "wc": wc,
            "overlap": overlap,
            "tech": has_technical_notation(q_text),
        })

    # Pick 10 distinct-document queries:
    #   3 exact_keyword (overlap >= 4, non-technical or straightforward exact phrasing)
    #   4 semantic_paraphrase (overlap <= 1)
    #   3 terminology_ambiguous (technical notation present and 1 <= overlap <= 4)
    selected_q = []
    used_dids = set()

    # 4 semantic_paraphrase (prefer overlap == 0 first, then overlap == 1)
    para_cands = sorted(
        [c for c in candidates if c["overlap"] <= 1],
        key=lambda c: (c["overlap"], c["wc"], c["did"]),
    )
    for c in para_cands:
        if c["did"] in used_dids:
            continue
        selected_q.append({**c, "category": "semantic_paraphrase"})
        used_dids.add(c["did"])
        if len(selected_q) == 4:
            break

    # 3 exact_keyword (overlap >= 4, clean keyword overlap)
    exact_cands = sorted(
        [c for c in candidates if c["overlap"] >= 4 and not c["tech"]],
        key=lambda c: (-c["overlap"], c["wc"], c["did"]),
    )
    for c in exact_cands:
        if c["did"] in used_dids:
            continue

        selected_q.append({**c, "category": "exact_keyword"})
        used_dids.add(c["did"])
        if sum(1 for q in selected_q if q["category"] == "exact_keyword") == 3:
            break

    # Fallback if < 3 non-tech exact_keyword
    if sum(1 for q in selected_q if q["category"] == "exact_keyword") < 3:
        for c in sorted([c for c in candidates if c["overlap"] >= 4], key=lambda c: (-c["overlap"], c["wc"])):

            if c["did"] in used_dids:
                continue

            selected_q.append({**c, "category": "exact_keyword"})
            used_dids.add(c["did"])
            if sum(1 for q in selected_q if q["category"] == "exact_keyword") == 3:
                break

    # 3 terminology_ambiguous (technical symbols/acronyms + moderate overlap 1..4)
    term_cands = sorted(
        [c for c in candidates if c["tech"] and 1 <= c["overlap"] <= 4],
        key=lambda c: (c["overlap"], c["wc"], c["did"]),
    )
    for c in term_cands:
        if c["did"] in used_dids:
            continue

        selected_q.append({**c, "category": "terminology_ambiguous"})
        used_dids.add(c["did"])
        if sum(1 for q in selected_q if q["category"] == "terminology_ambiguous") == 3:
            break

    assert len(selected_q) == 10, f"Expected 10 queries, got {len(selected_q)}"

    # Build 20 distractor documents from short SciFact abstracts that share domain
    # keywords with the 10 anchor documents (creates realistic topic clusters).
    anchor_tokens = set()
    for q in selected_q:
        anchor_tokens |= (content_tokens(f"{q['doc']['title']} {q['doc']['text']}") & DOMAIN_KEYWORDS)

    distractors = []
    for did, doc in corpus.items():
        if did in used_dids or not doc["title"] or not doc["text"]:
            continue

        wc = len(doc["text"].split())
        if not (55 <= wc <= 175):
            continue

        toks = content_tokens(f"{doc['title']} {doc['text']}")
        shared_domain = len(toks & anchor_tokens)
        if shared_domain >= 2:
            distractors.append((shared_domain, wc, did, doc))

    distractors.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen_distractors = distractors[:20]

    # Combine 10 anchor docs + 20 distractors = 30 docs, sorted deterministically by scifact_id
    combined_docs = [(q["did"], q["doc"]) for q in selected_q] + [(d[2], d[3]) for d in chosen_distractors]
    combined_docs.sort(key=lambda x: int(x[0]) if x[0].isdigit() else x[0])

    id_map = {}
    corpus_out = []
    for idx, (sid, doc) in enumerate(combined_docs, start=1):
        doc_id = f"doc_{idx:02d}"
        id_map[sid] = doc_id
        corpus_out.append({
            "doc_id": doc_id,
            "scifact_id": sid,
            "title": doc["title"],
            "text": doc["text"],
            "word_count": len(doc["text"].split()),
        })

    # Order queries deterministically by category then scifact_query_id
    cat_order = {"exact_keyword": 0, "semantic_paraphrase": 1, "terminology_ambiguous": 2}
    selected_q.sort(key=lambda q: (cat_order[q["category"]], int(q["qid"]) if q["qid"].isdigit() else q["qid"]))

    queries_out = []
    for idx, q in enumerate(selected_q, start=1):
        queries_out.append({
            "query_id": f"q_{idx:02d}",
            "scifact_query_id": q["qid"],
            "query": q["query"],
            "category": q["category"],
            "relevant_doc_ids": [id_map[q["did"]]],
            "lexical_overlap_count": q["overlap"],
        })

    return corpus_out, queries_out


def main() -> None:
    print("=" * 60)
    print("SciFact Curated Subset Preparation (30 Docs, 10 Queries)")
    print("=" * 60)

    download_scifact()
    corpus, queries, qrels = load_scifact()
    print(f"  Full SciFact: {len(corpus)} docs, {len(queries)} claims, {len(qrels)} qrels")

    corpus_out, queries_out = curate_subset(corpus, queries, qrels)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus_out, f, indent=2, ensure_ascii=False)
    with open(DATA_DIR / "queries.json", "w", encoding="utf-8") as f:
        json.dump(queries_out, f, indent=2, ensure_ascii=False)

    wcs = [d["word_count"] for d in corpus_out]
    print(f"  Saved {len(corpus_out)} docs (words: min={min(wcs)}, median={sorted(wcs)[15]}, max={max(wcs)})")
    print(f"  Saved {len(queries_out)} distinct-target queries:")
    for q in queries_out:
        print(f"    [{q['query_id']}] ({q['category']:21s}, ov={q['lexical_overlap_count']}) -> {q['relevant_doc_ids']} | {q['query']}")


if __name__ == "__main__":
    main()
