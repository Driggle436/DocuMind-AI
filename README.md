# DocuMind AI

A Retrieval-Augmented Generation (RAG) document question-answering system that ingests PDFs, indexes semantic embeddings in FAISS, and generates grounded answers with inline `[filename, page]` citations.

## Architecture

```text
PDF Documents
     │
     ▼
Page-Aware Extraction (pdf_loader.py)
     │
     ▼
Overlapping Character Chunking (1000 chars, 150 overlap)
     │
     ▼
Dense Embeddings (sentence-transformers/all-MiniLM-L6-v2, 384-D)
     │
     ▼
FAISS Vector Store (IndexFlatIP + L2 Normalization)
     │
     ▼
Score-Filtered Retrieval + Grounded LLM Generation (Gemini)