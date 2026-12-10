#!/usr/bin/env python3
"""
Task 03 - Retrieval-Augmented Answers
A small, dependency-free RAG demo using TF-IDF vectors and cosine similarity.

Run:
    python rag_assistant.py
    python rag_assistant.py --docs documents --top-k 3

Add .txt or .md files to the documents/ folder. The program chunks and indexes
those files, retrieves relevant passages, and cites the source filename/chunk.
It refuses to answer when retrieval confidence is below the configured threshold.
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


SUPPORTED_EXTENSIONS = {".txt", ".md"}
DEFAULT_CHUNK_SIZE = 120
DEFAULT_OVERLAP = 25
DEFAULT_MIN_SCORE = 0.08

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "for", "from", "had", "has", "have", "he", "her", "hers",
    "him", "his", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "ours", "she", "so", "that", "the",
    "their", "theirs", "them", "there", "these", "they", "this", "those",
    "to", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "you", "your", "yours"
}


@dataclass
class Passage:
    source: str
    chunk_number: int
    text: str
    vector: Dict[str, float] | None = None


def tokenize(text: str) -> List[str]:
    """Lowercase tokenization with a small stop-word filter."""
    words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_'-]*", text.lower())
    return [word for word in words if word not in STOP_WORDS and len(word) > 1]


def split_into_chunks(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE,
                      overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """Split text into overlapping word chunks."""
    words = text.split()
    if not words:
        return []
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def load_documents(folder: Path) -> List[Passage]:
    """Load .txt and .md files and convert them into Passage objects."""
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Documents folder does not exist: {folder}")

    passages: List[Passage] = []
    files = sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in files:
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"[Warning] Skipping non-UTF-8 file: {file_path}")
            continue

        relative_name = str(file_path.relative_to(folder))
        chunks = split_into_chunks(content)
        for index, chunk in enumerate(chunks, start=1):
            passages.append(Passage(relative_name, index, chunk))

    return passages


def build_tfidf_vectors(passages: List[Passage]) -> None:
    """Build TF-IDF document vectors (the retrieval embeddings)."""
    tokenized = [tokenize(passage.text) for passage in passages]
    document_frequency: Counter[str] = Counter()

    for tokens in tokenized:
        document_frequency.update(set(tokens))

    total_documents = max(len(passages), 1)

    for passage, tokens in zip(passages, tokenized):
        term_counts = Counter(tokens)
        total_terms = max(sum(term_counts.values()), 1)
        vector: Dict[str, float] = {}

        for term, count in term_counts.items():
            tf = count / total_terms
            # Smooth IDF so every term has a finite positive weight.
            idf = math.log((1 + total_documents) / (1 + document_frequency[term])) + 1
            vector[term] = tf * idf

        passage.vector = vector


def cosine_similarity(left: Dict[str, float], right: Dict[str, float]) -> float:
    """Cosine similarity between two sparse vectors."""
    if not left or not right:
        return 0.0

    smaller, larger = (left, right) if len(left) < len(right) else (right, left)
    dot_product = sum(value * larger.get(term, 0.0)
                      for term, value in smaller.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))

    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot_product / (left_norm * right_norm)


def embed_query(query: str, passages: List[Passage]) -> Dict[str, float]:
    """Create a query vector using the same vocabulary/IDF as the documents."""
    all_terms = set()
    document_frequency: Counter[str] = Counter()
    for passage in passages:
        if passage.vector:
            all_terms.update(passage.vector.keys())

    query_terms = tokenize(query)
    query_counts = Counter(term for term in query_terms if term in all_terms)
    total_terms = max(sum(query_counts.values()), 1)
    vector = {}

    for term, count in query_counts.items():
        df = sum(1 for passage in passages
                 if passage.vector and term in passage.vector)
        idf = math.log((1 + max(len(passages), 1)) / (1 + df)) + 1
        vector[term] = (count / total_terms) * idf

    return vector


def retrieve(query: str, passages: List[Passage], top_k: int = 3
             ) -> List[Tuple[float, Passage]]:
    """Return the top-k passages ranked by cosine similarity."""
    query_vector = embed_query(query, passages)
    ranked = []
    for passage in passages:
        score = cosine_similarity(query_vector, passage.vector or {})
        ranked.append((score, passage))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[:max(1, top_k)]


def make_answer(query: str, results: List[Tuple[float, Passage]],
                min_score: float = DEFAULT_MIN_SCORE) -> str:
    """
    Create a concise extractive answer from retrieved source sentences.
    Every returned sentence is taken from a retrieved passage.
    """
    if not results or results[0][0] < min_score:
        return ("I couldn't find that information in the provided documents. "
                "Please add a relevant document and try again.")

    query_terms = set(tokenize(query))
    candidates = []

    for score, passage in results:
        if score < min_score:
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n+", passage.text)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            sentence_terms = set(tokenize(sentence))
            overlap = len(query_terms & sentence_terms)
            if overlap:
                candidates.append((overlap, score, sentence, passage))

    if not candidates:
        score, passage = results[0]
        return (f"Relevant passage: {passage.text}\n"
                f"Source: {passage.source} (chunk {passage.chunk_number})")

    # Prefer sentences sharing query terms; preserve source evidence.
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = []
    seen = set()
    for _, _, sentence, passage in candidates:
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        selected.append((sentence, passage))
        if len(selected) == 3:
            break

    answer_lines = [sentence for sentence, _ in selected]
    sources = []
    for _, passage in selected:
        citation = f"{passage.source} (chunk {passage.chunk_number})"
        if citation not in sources:
            sources.append(citation)

    return (" ".join(answer_lines) + "\n\nSources:\n" +
            "\n".join(f"- {source}" for source in sources))


def run_cli(args: argparse.Namespace) -> int:
    docs_folder = Path(args.docs)
    try:
        passages = load_documents(docs_folder)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        return 1

    if not passages:
        print(f"No .txt or .md documents found in '{docs_folder}'.")
        print("Add documents to that folder and run the program again.")
        return 1

    build_tfidf_vectors(passages)
    print(f"Indexed {len(passages)} chunks from '{docs_folder}'.")
    print("Ask a question about your documents. Type 'exit' to stop.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not question:
            print("Please enter a question.")
            continue

        results = retrieve(question, passages, top_k=args.top_k)
        print("\nAnswer:")
        print(make_answer(question, results, min_score=args.min_score))
        print("\nRetrieved passages:")
        for score, passage in results:
            if score <= 0:
                continue
            print(f"\n[{passage.source} | chunk {passage.chunk_number} "
                  f"| similarity {score:.3f}]")
            print(passage.text)
        print("\n" + "-" * 65 + "\n")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask questions using your own .txt and .md documents."
    )
    parser.add_argument("--docs", default="documents",
                        help="Folder containing .txt and .md files (default: documents)")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Number of passages to retrieve (default: 3)")
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE,
                        help="Minimum cosine similarity required to answer")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not 0 <= args.min_score <= 1:
        parser.error("--min-score must be between 0 and 1")

    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
