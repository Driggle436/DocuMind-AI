
import fitz
from pathlib import Path


def load_pdf(file_path):

    document = fitz.open(file_path)

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text("text")

        if text.strip():

            pages.append({
                "text": text.strip(),
                "metadata": {
                    "source": Path(file_path).name,
                    "page": page_number + 1
                }
            })

    document.close()

    return pages
