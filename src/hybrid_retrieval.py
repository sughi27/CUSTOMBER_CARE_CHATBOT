
import faiss
import numpy as np
import re

from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi


# 1. Load chunks
with open("data/chunks.txt", "r", encoding="utf-8") as file:
    text = file.read()

chunks = [
    chunk.strip()
    for chunk in re.split(r"--- Chunk \d+ ---", text)
    if chunk.strip()
]


# 2. Load FAISS index
index = faiss.read_index("data/faiss_index.bin")


# 3. Load embedding model
model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 4. Prepare BM25
tokenized_chunks = [
    chunk.lower().split()
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)


# 5. Hybrid Retrieval Function
def retrieve(query, top_k=3):

    # FAISS semantic retrieval
    query_embedding = np.array(
        list(model.embed([query])),
        dtype=np.float32
    )

    faiss.normalize_L2(query_embedding)

    faiss_scores, faiss_indices = index.search(
        query_embedding, top_k
    )

    # Store FAISS similarity scores by chunk index
    similarity_scores = {
        int(idx): float(score)
        for idx, score in zip(
            faiss_indices[0],
            faiss_scores[0]
        )
        if idx != -1
    }


    # BM25 keyword retrieval
    tokenized_query = query.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_indices = np.argsort(
        bm25_scores
    )[::-1][:top_k]


    # 6. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}

    k = 60

    for rank, idx in enumerate(
        faiss_indices[0], start=1
    ):
        if idx != -1:
            rrf_scores[int(idx)] = (
                rrf_scores.get(int(idx), 0)
                + 1 / (k + rank)
            )

    for rank, idx in enumerate(
        bm25_indices, start=1
    ):
        rrf_scores[int(idx)] = (
            rrf_scores.get(int(idx), 0)
            + 1 / (k + rank)
        )


    # 7. Final hybrid ranking
    final_results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )


    # 8. Return results and similarity scores
    return final_results, chunks, similarity_scores
