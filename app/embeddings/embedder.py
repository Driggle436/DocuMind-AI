from sentence_transformers import SentenceTransformer

# Load the model once at module level so it isn't reloaded on every call
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Convert a list of strings into 384-dimensional float vectors."""
    if not texts:
        return []
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """Attach an 'embedding' vector to each chunk dictionary from process_pages()."""
    if not chunks:
        return []

    texts = [chunk["text"] for chunk in chunks]
    vectors = generate_embeddings(texts)

    embedded_chunks = []
    for chunk, vector in zip(chunks, vectors):
        enriched = chunk.copy()
        enriched["embedding"] = vector
        embedded_chunks.append(enriched)

    return embedded_chunks