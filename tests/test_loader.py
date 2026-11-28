
from app.ingestion.pdf_loader import load_pdf

pages = load_pdf("data/uploads/sample.pdf")

print("Total pages extracted:", len(pages))

for page in pages:

    print("\n--------------------")
    print("Metadata:", page["metadata"])
    print("Extracted text:")
    print(page["text"][:500])
