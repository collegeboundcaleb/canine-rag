from typing import Protocol

from supabase.httpx import create_client

from canine_rag.rag.models import RetrievedChunk


class QueryEmbedder(Protocol):
    def embed_query(self, query: str) -> list[float]: ...


class SupabaseRetriever:
    def __init__(
        self, supabase_url: str, supabase_key: str, embedder: QueryEmbedder
    ) -> None:
        self._client = create_client(supabase_url, supabase_key)
        self._embedder = embedder

    def retrieve(
        self, query: str, top_k: int = 5, min_similarity: float = 0.0
    ) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        embedding = self._embedder.embed_query(query)
        response = self._client.rpc(
            "match_chunks",
            params={
                "query_embedding": embedding,
                "match_count": top_k,
                "min_similarity": min_similarity,
            },
        ).execute()
        return [
            RetrievedChunk(
                id=row["id"],
                page_url=row["page_url"],
                page_title=row["page_title"],
                section_heading=row["section_heading"],
                content=row["content"],
                similarity=row["similarity"],
            )
            for row in response.data
        ]
