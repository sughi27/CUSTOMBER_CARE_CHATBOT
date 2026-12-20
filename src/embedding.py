
from fastembed import TextEmbedding
import numpy as np

# Load chunks
with open("data/chunks.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Split individual chunks
chunks = [
    chunk.strip()
    for chunk in text.split("--- Chunk")
    if chunk.strip()
]

# Load embedding model
model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Generate embeddings
embeddings = list(model.embed(chunks))

# Convert to NumPy array
embeddings = np.array(embeddings, dtype=np.float32)

# Display results
print("Total Chunks:", len(chunks))
print("Embedding Shape:", embeddings.shape)

print("\nFirst Chunk Embedding:")
print(embeddings[0])

# Save embeddings
np.save("data/embeddings.npy", embeddings)

print("\nEmbeddings generated successfully!")
