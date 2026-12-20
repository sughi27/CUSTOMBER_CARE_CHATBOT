from rank_bm25 import BM25Okapi
import re

# Load chunks
with open("data/chunks.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Separate chunks
chunks = [
    chunk.strip()
    for chunk in re.split(r"--- Chunk \d+ ---", text)
    if chunk.strip()
]

# Tokenization
tokenized_chunks = [
    chunk.lower().split()
    for chunk in chunks
]

# Create BM25 model
bm25 = BM25Okapi(tokenized_chunks)

# Test query
query = "How can I track my order?"

tokenized_query = query.lower().split()

# Retrieve top 3 results
scores = bm25.get_scores(tokenized_query)

top_indices = scores.argsort()[::-1][:3]

print("BM25 Retrieval Results:")

for rank, index in enumerate(top_indices, start=1):
    print(f"\nRank {rank}")
    print("Score:", scores[index])
    print(chunks[index])