import json
import os
import faiss
import numpy as np
from app.embeddings.embedder import generate_embeddings


class FaissVectorStore:
    """Stores 384-D chunk embeddings in FAISS and maps indices back to chunk metadata."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        # Inner product on unit-normalized MiniLM vectors equals cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        self.records: list[dict] = []

    def add_chunks(self, embedded_chunks: list[dict]) -> None:
        if not embedded_chunks:
            return

        vectors = np.array(
            [chunk["embedding"] for chunk in embedded_chunks],
            dtype=np.float32,
        )
        faiss.normalize_L2(vectors)
        self.index.add(vectors)

        for chunk in embedded_chunks:
            self.records.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"].copy(),
            })

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if self.index.ntotal == 0 or not query.strip():
            return []

        query_vec = np.array(generate_embeddings([query]), dtype=np.float32)
        faiss.normalize_L2(query_vec)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            record = self.records[idx].copy()
            record["score"] = float(score)
            results.append(record)

        return results

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "records.json"), "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    def load(self, directory: str) -> None:
        index_path = os.path.join(directory, "index.faiss")
        records_path = os.path.join(directory, "records.json")
        if not os.path.exists(index_path) or not os.path.exists(records_path):
            raise FileNotFoundError(f"Missing FAISS index files in {directory}")

        self.index = faiss.read_index(index_path)
        with open(records_path, "r", encoding="utf-8") as f:
            self.records = json.load(f)