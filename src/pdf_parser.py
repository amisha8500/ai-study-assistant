from pathlib import Path # path helps python with with file and folder paths

import pymupdf 

PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_DIRECTORY = PROJECT_DIR / "data" / "raw"

def extract_pdf(pdf_path):
    '''Extract text from a PDF while retaining page numbers.'''
    pages = [] # will hold extracted info for every page

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text", sort=True).strip()
            pages.append(
            {
                "document": pdf_path.name,
                "page": page_number,
                "text": text,
            }
        )
    return pages
            

def main():
    """Find and process every PDF in the data/raw folder."""

    pdf_files = list(PDF_DIRECTORY.glob("*.pdf"))

    # Stop if the folder does not contain any PDFs.
    if not pdf_files:
        print(f"No PDFs found in {PDF_DIRECTORY}")
        return

    # Extract and summarize each PDF.
    for pdf_file in pdf_files:
        pages = extract_pdf(pdf_file)

        total_characters = sum(
            len(page["text"]) for page in pages
        )

        print(f"\nDocument: {pdf_file.name}")
        print(f"Pages extracted: {len(pages)}")
        print(f"Characters extracted: {total_characters}")

        # Show the first 300 characters from the first page.
        if pages:
            preview = pages[0]["text"][:300]
            print(f"First-page preview:\n{preview}")



if __name__ == "__main__":
    main()

