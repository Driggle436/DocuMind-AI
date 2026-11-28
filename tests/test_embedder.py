import numpy as np
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import process_pages
from app.embeddings.embedder import embed_chunks, generate_embeddings

# 1. Semantic similarity sanity check
sentences = [
    "What is machine learning?",
    "Explain ML.",
    "How do you bake a chocolate cake?"
]
vecs = np.array(generate_embeddings(sentences))

# Cosine similarity (all-MiniLM-L6-v2 outputs normalized vectors, so dot product == cosine similarity)
sim_related = np.dot(vecs[0], vecs[1])
sim_unrelated = np.dot(vecs[0], vecs[2])

print(f"Embedding dimension: {vecs.shape[1]}")
print(f"Similarity (ML vs ML): {sim_related:.4f}")
print(f"Similarity (ML vs Cake): {sim_unrelated:.4f}")

# 2. End-to-end test with your PDF chunks
pages = load_pdf("data/uploads/sample.pdf")
chunks = process_pages(pages)
embedded_chunks = embed_chunks(chunks[:5])  # test first 5 chunks

print("\nEmbedded chunks count:", len(embedded_chunks))
print("Sample chunk keys:", list(embedded_chunks[0].keys()))
print("Sample vector length:", len(embedded_chunks[0]["embedding"]))