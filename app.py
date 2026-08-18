import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

# to use: streamlit run app.py
# to stop: ctrl + c


# Allow app.py to import files from the src folder.
PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from chunker import process_all_pdfs
from retriever import (
    MODEL_NAME,
    create_chunk_embeddings,
    retrieve_chunks,
)
from study_assistant import generate_answer


st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def load_study_assistant():
    """Load the documents, embeddings, models and Gemini client once."""

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY was not found. "
            "Check the .env file in your project folder."
        )

    chunks = process_all_pdfs()

    if not chunks:
        raise ValueError(
            "No document chunks were created. "
            "Check that PDFs exist inside data/raw."
        )

    embedding_model = SentenceTransformer(MODEL_NAME)

    chunk_embeddings = create_chunk_embeddings(
        embedding_model,
        chunks,
    )

    gemini_client = genai.Client(api_key=api_key)

    return {
        "chunks": chunks,
        "embedding_model": embedding_model,
        "chunk_embeddings": chunk_embeddings,
        "gemini_client": gemini_client,
    }


def display_sources(sources):
    """Display retrieved passages inside an expandable section."""

    with st.expander("View retrieved sources"):
        for source_number, source in enumerate(sources, start=1):
            st.markdown(
                f"**{source_number}. `{source['document']}` — "
                f"page {source['page']}**"
            )

            st.caption(
                f"Similarity score: "
                f"{source['similarity_score']:.3f}"
            )

            st.write(source["text"])

            if source_number < len(sources):
                st.divider()


def display_message(message):
    """Display one stored chat message."""

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            display_sources(message["sources"])


st.title("📚 AI Study Assistant")

st.write(
    "Ask questions about your uploaded course material. "
    "Answers are generated using retrieved passages from your notes."
)

st.caption(
    "Answers may contain mistakes. Always verify important information "
    "against the cited course material."
)


# Load the models and documents.
try:
    with st.spinner("Loading course material and AI models..."):
        resources = load_study_assistant()

except Exception as error:
    st.error("The study assistant could not start.")
    st.code(str(error))
    st.stop()


# Create chat history when the app starts.
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages after every Streamlit rerun.
for stored_message in st.session_state.messages:
    display_message(stored_message)


# Display the question input.
question = st.chat_input(
    "Ask a question about your course material"
)


if question:
    user_message = {
        "role": "user",
        "content": question,
    }

    st.session_state.messages.append(user_message)
    display_message(user_message)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the course material..."):
                retrieved_chunks = retrieve_chunks(
                    question=question,
                    model=resources["embedding_model"],
                    chunks=resources["chunks"],
                    chunk_embeddings=resources["chunk_embeddings"],
                )

            with st.spinner("Generating an answer..."):
                answer = generate_answer(
                    client=resources["gemini_client"],
                    question=question,
                    retrieved_chunks=retrieved_chunks,
                )

            st.markdown(answer)
            display_sources(retrieved_chunks)

            assistant_message = {
                "role": "assistant",
                "content": answer,
                "sources": retrieved_chunks,
            }

            st.session_state.messages.append(assistant_message)

        except Exception as error:
            error_message = (
                "I could not generate an answer. "
                "Please try again."
            )

            st.error(error_message)
            st.code(str(error))

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                }
            )