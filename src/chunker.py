from pdf_parser import PDF_DIRECTORY, extract_pdf


CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


def chunk_page(page_data, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split one page of extracted text into overlapping word chunks."""

    words = page_data["text"].split()
    chunks = []

    if not words:
        return chunks

    start = 0
    chunk_number = 1

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunk_text = " ".join(words[start:end])

        chunk = {
            "chunk_id": (
                f"{page_data['document']}"
                f"_page_{page_data['page']}"
                f"_chunk_{chunk_number}"
            ),
            "document": page_data["document"],
            "page": page_data["page"],
            "chunk_number": chunk_number,
            "text": chunk_text,
        }

        chunks.append(chunk)

        # Stop after the final chunk.
        if end == len(words):
            break

        # Move forward while retaining some words from the previous chunk.
        start = end - overlap
        chunk_number += 1

    return chunks


def process_all_pdfs():
    """Extract and chunk every PDF in the data/raw folder."""

    all_chunks = []
    pdf_files = sorted(PDF_DIRECTORY.glob("*.pdf"))

    for pdf_file in pdf_files:
        pages = extract_pdf(pdf_file)

        for page in pages:
            page_chunks = chunk_page(page)
            all_chunks.extend(page_chunks)

    return all_chunks


def main():
    chunks = process_all_pdfs()

    if not chunks:
        print("No text chunks were created.")
        return

    print(f"Total chunks created: {len(chunks)}")

    # Display the first three chunks to check the results.
    for chunk in chunks[:3]:
        print("\n" + "=" * 60)
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Document: {chunk['document']}")
        print(f"Page: {chunk['page']}")
        print(f"Chunk number: {chunk['chunk_number']}")
        print(f"Words: {len(chunk['text'].split())}")
        print("\nText:")
        print(chunk["text"])


if __name__ == "__main__":
    main()