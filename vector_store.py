from __future__ import annotations

import re
from typing import Dict, List

from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec


class OpenAICompatibleEmbeddingClient:
    def __init__(self, api_key: str, base_url: str, model_name: str, dimension: int) -> None:
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.model_name = model_name
        self.dimension = dimension

    def embed(self, input_texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(
            model=self.model_name,
            input=input_texts,
        )
        vectors = [item.embedding for item in response.data]
        if vectors and len(vectors[0]) != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {len(vectors[0])}."
            )
        return vectors


class VectorStore:
    def __init__(
        self,
        openai_api_key: str,
        api_base_url: str,
        embedding_model: str,
        pinecone_api_key: str,
        pinecone_index_name: str,
        pinecone_cloud: str,
        pinecone_region: str,
        embedding_dimension: int = 1536,
    ) -> None:
        self.embedding_client = OpenAICompatibleEmbeddingClient(
            api_key=openai_api_key,
            base_url=api_base_url,
            model_name=embedding_model,
            dimension=embedding_dimension,
        )
        self.pc = Pinecone(api_key=pinecone_api_key)
        self.index_name = pinecone_index_name

        index_names = [index["name"] for index in self.pc.list_indexes()]
        if self.index_name not in index_names:
            self.pc.create_index(
                name=self.index_name,
                dimension=embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=pinecone_cloud, region=pinecone_region),
            )

        self.index = self.pc.Index(self.index_name)

    @staticmethod
    def _safe_id(source_name: str, idx: int) -> str:
        safe_source = re.sub(r"[^a-zA-Z0-9_-]", "-", source_name).strip("-")
        return f"{safe_source}-{idx}"

    def count(self) -> int:
        stats = self.index.describe_index_stats()
        return int(stats.get("total_vector_count", 0))

    def add_chunks(self, source_name: str, chunks: List[str]) -> int:
        if not chunks:
            return 0

        existing_count = self.count()
        embeddings = self.embedding_client.embed(chunks)
        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            vectors.append(
                {
                    "id": self._safe_id(source_name, existing_count + i),
                    "values": embedding,
                    "metadata": {"source": source_name, "chunk_index": i, "text": chunk},
                }
            )

        self.index.upsert(vectors=vectors)
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, str]]:
        if self.count() == 0:
            return []

        query_vector = self.embedding_client.embed([query])[0]
        results = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        )

        formatted: List[Dict[str, str]] = []
        for match in results.get("matches", []):
            metadata = match.get("metadata", {})
            formatted.append(
                {
                    "text": metadata.get("text", ""),
                    "source": metadata.get("source", "unknown"),
                    "similarity": f"{float(match.get('score', 0.0)):.4f}",
                }
            )
        return formatted
