import argparse
import sys
from app.vectorstore.faiss_store import FaissVectorStore
from app.rag.generator import generate_answer


def filter_hits_by_score(hits: list[dict], min_score: float) -> list[dict]:
    """Keep only retrieved chunks whose cosine similarity meets min_score."""
    return [hit for hit in hits if hit.get("score", 0.0) >= min_score]


def run_cli(index_dir: str, top_k: int, min_score: float, model: str) -> None:
    store = FaissVectorStore(dimension=384)
    store.load(index_dir)

    print(f"Loaded {store.index.ntotal} chunks from '{index_dir}'.")
    print("Type your question and press Enter (or type 'exit' / 'quit' to stop).\n")

    while True:
        try:
            question = input("DocuMind> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting DocuMind AI.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting DocuMind AI.")
            break

        raw_hits = store.search(question, top_k=top_k)
        filtered_hits = filter_hits_by_score(raw_hits, min_score=min_score)

        if not filtered_hits:
            print(f"No chunks met the similarity threshold ({min_score:.2f}). Try lowering --min-score or rephrasing.\n")
            continue

        answer = generate_answer(question, filtered_hits, model=model)
        print("\n--- Answer ---")
        print(answer)
        print("\n--- Retrieved Sources ---")
        for hit in filtered_hits:
            src = hit["metadata"].get("source", "unknown")
            pg = hit["metadata"].get("page", "N/A")
            print(f"- {hit['chunk_id']} | {src}, p. {pg} | score: {hit['score']:.4f}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind AI CLI query interface")
    parser.add_argument("--index-dir", default="data/index_store", help="Path to saved FAISS index")
    parser.add_argument("--top-k", type=int, default=4, help="Number of top chunks to retrieve")
    parser.add_argument("--min-score", type=float, default=0.20, help="Minimum cosine similarity threshold")
    parser.add_argument("--model", default="gemini-3.8-flash", help="Gemini model name")
    args = parser.parse_args()

    run_cli(
        index_dir=args.index_dir,
        top_k=args.top_k,
        min_score=args.min_score,
        model=args.model,
    )


if __name__ == "__main__":
    sys.exit(main())