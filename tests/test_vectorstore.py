from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import process_pages
from app.embeddings.embedder import embed_chunks
from app.vectorstore.faiss_store import FaissVectorStore

pages = load_pdf("data/uploads/sample.pdf")
chunks = process_pages(pages)
embedded_chunks = embed_chunks(chunks)

store = FaissVectorStore(dimension=384)
store.add_chunks(embedded_chunks)
store.save("data/index_store")

reloaded = FaissVectorStore(dimension=384)
reloaded.load("data/index_store")

query = "summary of main topics in this document"
hits = reloaded.search(query, top_k=3)

print("Total indexed vectors:", reloaded.index.ntotal)
for rank, hit in enumerate(hits, start=1):
    print(f"\n--- Result {rank} (score: {hit['score']:.4f}) ---")
    print("Chunk ID:", hit["chunk_id"])
    print("Metadata:", hit["metadata"])
    print("Preview:", hit["text"][:220])