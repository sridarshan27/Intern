# Searchable Vector Database with Streamlit

This project lets you upload documents, convert them into embeddings using OpenAI-compatible APIs, store vectors in Pinecone, and run semantic search from a Streamlit UI.

## Features

- Upload `.txt`, `.pdf`, and `.docx` files
- Automatic text chunking
- Embeddings via OpenAI `text-embedding-3-small`
- Vector storage and retrieval with Pinecone
- Semantic search with top-k results and similarity score

## Project Structure

- `app.py` - Streamlit app entrypoint
- `document_utils.py` - text extraction + chunking
- `vector_store.py` - Pinecone wrapper
- `requirements.txt` - Python dependencies
- `.env.example` - environment variable template

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Add your API keys:

   - Copy `.env.example` to `.env`
   - Set:

   ```env
   OPENAI_API_KEY=your_openai_or_openrouter_key_here
   OPENAI_BASE_URL=https://openrouter.ai/api/v1
   EMBEDDING_MODEL=openai/text-embedding-3-small
   PINECONE_API_KEY=your_pinecone_api_key_here
   PINECONE_INDEX_NAME=documents-index
   PINECONE_CLOUD=aws
   PINECONE_REGION=us-east-1
   ```

4. Run the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repo.
2. Create app at [https://share.streamlit.io](https://share.streamlit.io).
3. In app settings, add secrets:

   - `OPENAI_API_KEY`
   - `OPENAI_BASE_URL`
   - `EMBEDDING_MODEL`
   - `PINECONE_API_KEY`
   - `PINECONE_INDEX_NAME`
   - `PINECONE_CLOUD`
   - `PINECONE_REGION`

4. Deploy with `app.py` as main file.

## Notes

- Re-indexing adds more vectors into your Pinecone index.
- To reset data, delete vectors or recreate the Pinecone index.
