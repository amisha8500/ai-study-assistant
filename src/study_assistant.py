import os

from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

from chunker import process_all_pdfs
from retriever import (
    MODEL_NAME,
    create_chunk_embeddings,
    retrieve_chunks,
)


GEMINI_MODEL = "gemini-3.5-flash-lite"


def build_context(retrieved_chunks):
    """Format retrieved chunks for the Gemini prompt."""

    context_sections = []

    for source_number, chunk in enumerate(retrieved_chunks, start=1):
        section = (
            f"[Source {source_number}]\n"
            f"Document: {chunk['document']}\n"
            f"Page: {chunk['page']}\n"
            f"Content:\n{chunk['text']}"
        )

        context_sections.append(section)

    return "\n\n".join(context_sections)


def generate_answer(client, question, retrieved_chunks):
    """Ask Gemini to answer using only the retrieved course material."""

    context = build_context(retrieved_chunks)

    prompt = f"""
You are an educational study assistant.

Answer the student's question using only the course-material
sources provided below.

Instructions:
1. Do not use outside knowledge.
2. Do not invent facts, definitions, formulas, or citations.
3. If the sources do not contain enough information, say:
   "I could not find enough information in the provided course material."
4. Explain the answer clearly and simply.
5. Cite supporting information using the document and page number.
6. Keep the answer focused on the student's question.

Student question:
{question}

Course-material sources:
{context}
"""

    response = client.interactions.create(
        model=GEMINI_MODEL,
        input=prompt,
    )

    return response.output_text


def display_sources(retrieved_chunks):
    """Display the passages used to generate the answer."""

    print("\nRetrieved sources:")

    for source_number, chunk in enumerate(retrieved_chunks, start=1):
        print(
            f"{source_number}. "
            f"{chunk['document']}, "
            f"page {chunk['page']} "
            f"(similarity: {chunk['similarity_score']:.3f})"
        )


def main():
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY was not found. "
            "Check the .env file in your project folder."
        )

    print("Processing course documents...")
    chunks = process_all_pdfs()

    if not chunks:
        print("No document chunks were created.")
        return

    print(f"Created {len(chunks)} chunks.")

    print(f"\nLoading embedding model: {MODEL_NAME}")
    embedding_model = SentenceTransformer(MODEL_NAME)

    print("\nCreating document embeddings...")
    chunk_embeddings = create_chunk_embeddings(
        embedding_model,
        chunks,
    )

    gemini_client = genai.Client(api_key=api_key)

    print("\nAI Study Assistant is ready.")
    print("Ask a question, or type 'quit' to stop.")

    while True:
        question = input("\nYour question: ").strip()

        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        retrieved_chunks = retrieve_chunks(
            question=question,
            model=embedding_model,
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
        )

        print("\nGenerating answer...")

        try:
            answer = generate_answer(
                client=gemini_client,
                question=question,
                retrieved_chunks=retrieved_chunks,
            )

            print("\nAnswer:\n")
            print(answer)

            display_sources(retrieved_chunks)

        except Exception as error:
            print("\nGemini could not generate an answer.")
            print(f"Error: {error}")


if __name__ == "__main__":
    main()