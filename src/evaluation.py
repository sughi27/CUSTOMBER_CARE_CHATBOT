
import faiss
import numpy as np
import re

from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

# Load chunks
with open("data/chunks.txt", "r", encoding="utf-8") as file:
    text = file.read()

chunks = [
    chunk.strip()
    for chunk in re.split(r"--- Chunk \d+ ---", text)
    if chunk.strip()
]

# Load FAISS index and embedding model
index = faiss.read_index("data/faiss_index.bin")

model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# BM25 setup
tokenized_chunks = [chunk.lower().split() for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks)

# Test queries and expected relevant questions
test_queries = [
    ("How can I track my order?", "How can I track my order?"),
    ("I want to cancel my purchase", "How can I cancel an order?"),
    ("How do I buy a product?", "How can I place an order?"),
    ("My package has not arrived", "What if my order is delayed?")
]

# Evaluation
hits = 0
reciprocal_ranks = []

for query, expected in test_queries:

    # FAISS search
    query_embedding = np.array(
        list(model.embed([query])), dtype=np.float32
    )
    faiss.normalize_L2(query_embedding)

    _, faiss_indices = index.search(query_embedding, 3)

    # BM25 search
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_indices = np.argsort(bm25_scores)[::-1][:3]

    # RRF
    rrf_scores = {}
    k = 60

    for rank, idx in enumerate(faiss_indices[0], 1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k + rank)

    for rank, idx in enumerate(bm25_indices, 1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k + rank)

    final_results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # Find expected result rank
    expected_rank = None

    for rank, (idx, score) in enumerate(final_results, 1):
        if expected.lower() in chunks[idx].lower():
            expected_rank = rank
            break

    if expected_rank is not None and expected_rank <= 3:
        hits += 1

    reciprocal_ranks.append(
        1 / expected_rank if expected_rank else 0
    )

    print("\nQuery:", query)
    print("Expected:", expected)
    print("Retrieved Rank:", expected_rank)

# Final metrics
hit_rate = hits / len(test_queries)
mrr = sum(reciprocal_ranks) / len(test_queries)

print("\n--- HYBRID EVALUATION ---")
print("Total Queries:", len(test_queries))
print("Hits@3:", hits)
print("Hit Rate@3:", round(hit_rate, 4))
print("MRR:", round(mrr, 4))
