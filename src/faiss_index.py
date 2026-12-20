import faiss
import numpy as np

# Load embeddings
embeddings = np.load("data/embeddings.npy")

# Convert to float32
embeddings = embeddings.astype("float32")

# Check embedding details
print("Embedding Shape:", embeddings.shape)
print("Total Vectors:", len(embeddings))

# Normalize embeddings
faiss.normalize_L2(embeddings)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)

# Add embeddings
index.add(embeddings)

# Save index
faiss.write_index(index, "data/faiss_index.bin")

print("FAISS Index Created Successfully!")
print("Total Vectors Stored:", index.ntotal)