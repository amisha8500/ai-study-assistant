from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from chunker import process_all_pdfs


MODEL_NAME = "all-MiniLM-L6-v2"
NUMBER_OF_RESULTS = 3


def create_chunk_embeddings(model, chunks):
    """Convert all document chunks into numerical embeddings."""

    chunk_texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode_document(
        chunk_texts,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    return embeddings


def retrieve_chunks(
    question,
    model,
    chunks,
    chunk_embeddings,
    number_of_results=NUMBER_OF_RESULTS,
):
    """Find the chunks most semantically similar to a question."""

    question_embedding = model.encode_query(
        [question],
        convert_to_numpy=True,
    )

    similarity_scores = cosine_similarity(
        question_embedding,
        chunk_embeddings,
    )[0]

    best_indices = similarity_scores.argsort()[::-1][:number_of_results]

    results = []

    for index in best_indices:
        result = chunks[index].copy()
        result["similarity_score"] = float(similarity_scores[index])
        results.append(result)

    return results


def display_results(results):
    """Print retrieved passages and their source information."""

    for position, result in enumerate(results, start=1):
        print("\n" + "=" * 70)
        print(f"Result {position}")
        print(f"Document: {result['document']}")
        print(f"Page: {result['page']}")
        print(f"Chunk: {result['chunk_number']}")
        print(f"Similarity: {result['similarity_score']:.3f}")
        print("\nText:")
        print(result["text"])


def main():
    print("Processing PDFs...")
    chunks = process_all_pdfs()

    if not chunks:
        print("No chunks were created. Check the PDFs in data/raw.")
        return

    print(f"Created {len(chunks)} chunks.")

    print(f"\nLoading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("\nCreating embeddings...")
    chunk_embeddings = create_chunk_embeddings(model, chunks)

    print("\nStudy-material search is ready.")
    print("Enter a question, or type 'quit' to stop.")

    while True:
        question = input("\nYour question: ").strip()

        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        results = retrieve_chunks(
            question=question,
            model=model,
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
        )

        display_results(results)


if __name__ == "__main__":
    main()