
def chunk_text(text, chunk_size=1000, overlap=150):

    # Validate input parameters
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    chunks = []

    start = 0

    while start < len(text):

        # Calculate the ending position
        end = min(start + chunk_size, len(text))

        # Extract the chunk
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop when we reach the end of the text
        if end == len(text):
            break

        # Move forward while keeping overlap
        start = end - overlap

    return chunks


def process_pages(pages, chunk_size=1000, overlap=150):

    all_chunks = []

    chunk_counter = 0

    for page in pages:

        # Extract text from the current page
        text = page["text"]

        # Divide page text into chunks
        page_chunks = chunk_text(
            text,
            chunk_size,
            overlap
        )

        for chunk in page_chunks:

            all_chunks.append({

                "chunk_id": f"chunk_{chunk_counter}",

                "text": chunk,

                "metadata": page["metadata"].copy()

            })

            chunk_counter += 1

    return all_chunks
