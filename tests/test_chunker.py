
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import process_pages, chunk_text

# Load the PDF
pages = load_pdf("data/uploads/sample.pdf")

# Process pages into chunks
chunks = process_pages(pages)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

# Display first 5 chunks
for chunk in chunks[:5]:

    print("\n-------------------------")

    print("Chunk ID:", chunk["chunk_id"])

    print("Metadata:", chunk["metadata"])

    print("Text:", chunk["text"][:300])


# Test overlap separately
sample = "A" * 250

test_chunks = chunk_text(
    sample,
    chunk_size=100,
    overlap=20
)

print("\nOverlap test:")
print("Number of chunks:", len(test_chunks))
print("First chunk length:", len(test_chunks[0]))
print("Second chunk length:", len(test_chunks[1]))

assert test_chunks[0][-20:] == test_chunks[1][:20]

print("Overlap verified successfully!")
