from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from document_utils import chunk_text, extract_text
from vector_store import VectorStore

load_dotenv()

st.set_page_config(page_title="Document Vector Search", page_icon="🔎", layout="wide")
st.title("🔎 Searchable Vector Database (Streamlit)")
st.caption("Upload files, create embeddings, and run semantic search.")


def get_api_key() -> str:
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    return st.session_state.get("openai_api_key", "").strip()


def get_api_base_url() -> str:
    return os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()


def get_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()


def get_pinecone_api_key() -> str:
    return os.getenv("PINECONE_API_KEY", "").strip()


def get_pinecone_index_name() -> str:
    return os.getenv("PINECONE_INDEX_NAME", "documents-index").strip()


def get_pinecone_cloud() -> str:
    return os.getenv("PINECONE_CLOUD", "aws").strip()


def get_pinecone_region() -> str:
    return os.getenv("PINECONE_REGION", "us-east-1").strip()


with st.sidebar:
    st.header("Configuration")
    st.text_input(
        "API Key (OpenAI/OpenRouter)",
        value=st.session_state.get("openai_api_key", ""),
        type="password",
        key="openai_api_key",
        help="Optional here if OPENAI_API_KEY is already set in .env",
    )
    st.caption(f"Base URL: `{get_api_base_url()}`")
    st.caption(f"Embedding model: `{get_embedding_model()}`")
    st.caption(f"Pinecone index: `{get_pinecone_index_name()}`")
    st.caption(f"Pinecone region: `{get_pinecone_cloud()}/{get_pinecone_region()}`")
    st.info("Your key is used only to generate embeddings.")

api_key = get_api_key()
if not api_key:
    st.warning("Set OPENAI_API_KEY in .env or enter it in the sidebar.")
    st.stop()

pinecone_api_key = get_pinecone_api_key()
if not pinecone_api_key:
    st.warning("Set PINECONE_API_KEY in .env.")
    st.stop()

try:
    store = VectorStore(
        openai_api_key=api_key,
        api_base_url=get_api_base_url(),
        embedding_model=get_embedding_model(),
        pinecone_api_key=pinecone_api_key,
        pinecone_index_name=get_pinecone_index_name(),
        pinecone_cloud=get_pinecone_cloud(),
        pinecone_region=get_pinecone_region(),
    )
except Exception as error:  # pragma: no cover - runtime UI path
    st.error(f"Failed to initialize vector store: {error}")
    st.stop()

left, right = st.columns([1, 1])

with left:
    st.subheader("1) Upload and Index Documents")
    uploaded_files = st.file_uploader(
        "Upload .txt, .pdf, or .docx",
        type=["txt", "pdf", "docx"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("Chunk size", min_value=300, max_value=2000, value=1000, step=100)
    overlap = st.slider("Chunk overlap", min_value=0, max_value=400, value=150, step=10)

    if st.button("Index Documents", type="primary"):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            total_chunks = 0
            with st.spinner("Reading files and building embeddings..."):
                for file in uploaded_files:
                    try:
                        content = extract_text(file.name, file.getvalue())
                        chunks = chunk_text(content, chunk_size=chunk_size, overlap=overlap)
                        added = store.add_chunks(file.name, chunks)
                        total_chunks += added
                    except Exception as error:  # pragma: no cover - runtime UI path
                        st.error(f"{file.name}: {error}")
            st.success(f"Indexed {total_chunks} chunks across {len(uploaded_files)} file(s).")

    st.metric("Total vectors in Pinecone", store.count())

with right:
    st.subheader("2) Semantic Search")
    query = st.text_area("Ask a question about your uploaded documents")
    top_k = st.slider("Top matches", min_value=1, max_value=10, value=5)

    if st.button("Search"):
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            with st.spinner("Searching..."):
                matches = store.search(query=query, top_k=top_k)

            if not matches:
                st.info("No results found. Upload documents first.")
            else:
                for i, match in enumerate(matches, start=1):
                    with st.expander(
                        f"Result {i} | source: {match['source']} | similarity: {match['similarity']}"
                    ):
                        st.write(match["text"])
