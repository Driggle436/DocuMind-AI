from app.vectorstore.faiss_store import FaissVectorStore
from app.rag.generator import generate_answer

store = FaissVectorStore(dimension=384)
store.load("data/index_store")

question = "What topics are covered regarding steel selection, forging, and heat treatment?"
hits = store.search(question, top_k=3)

answer = generate_answer(question, hits)
print(answer)