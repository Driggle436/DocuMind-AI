import os
from google import genai
from google.genai import types


def format_retrieved_context(hits: list[dict]) -> str:
    """Turn FAISS search hits into a numbered source block for the LLM."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        meta = hit.get("metadata", {})
        source = meta.get("source", "unknown")
        page = meta.get("page", "N/A")
        chunk_id = hit.get("chunk_id", f"chunk_{i}")
        text = hit.get("text", "").strip()
        blocks.append(
            f"[Source {i} | file: {source} | page: {page} | id: {chunk_id}]\n{text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_rag_prompt(question: str, hits: list[dict]) -> str:
    context = format_retrieved_context(hits)
    return f"""Answer the user's question using ONLY the provided document excerpts.
Rules:
1. Cite the exact file name and page number inline like [sample.pdf, p. 2] for every factual claim.
2. If the provided excerpts do not contain enough information to answer, state clearly what is missing instead of guessing.
3. Keep the answer concise, accurate, and directly tied to the text.

DOCUMENT EXCERPTS:
{context}

QUESTION:
{question}
"""


def generate_answer(question: str, hits: list[dict], model: str = "gemini-3.8-flash") -> str:
    if not hits:
        return "No relevant passages were found in the indexed documents."

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY in your environment before calling generate_answer().")

    client = genai.Client(api_key=api_key)
    prompt = build_rag_prompt(question, hits)

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
        ),
    )
    return response.text or ""