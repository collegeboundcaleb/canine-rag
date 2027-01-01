import sys

from canine_rag.config import get_settings
from canine_rag.indexing.embedder import GeminiEmbedder
from canine_rag.rag.generator import GeminiGenerator
from canine_rag.rag.retriever import SupabaseRetriever
from canine_rag.rag.service import RagService


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage: uv run python scripts/ask_cli.py "Your question here"')

    question = " ".join(sys.argv[1:])
    settings = get_settings()
    if not (
        settings.supabase_url
        and settings.supabase_service_key
        and settings.gemini_api_key
    ):
        raise SystemExit(
            "Missing SUPABASE_URL, SUPABASE_SERVICE_KEY, or GEMINI_API_KEY in .env"
        )

    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
    )
    retriever = SupabaseRetriever(
        supabase_url=settings.supabase_url,
        supabase_key=settings.supabase_service_key,
        embedder=embedder,
    )
    generator = GeminiGenerator(
        api_key=settings.gemini_api_key,
        model=settings.generation_model,
    )
    service = RagService(
        retriever=retriever,
        generator=generator,
        top_k=settings.rag_top_k,
        min_similarity=settings.rag_min_similarity,
    )

    result = service.ask(question)
    print(f"\nAnswered: {result.answered} ({result.latency_ms:.0f} ms)")
    print(f"\n{result.answer}\n")

    if result.citations:
        print("Citations:")
        for citation in result.citations:
            heading = (
                f" - {citation.section_heading}" if citation.section_heading else ""
            )
            print(
                f"  [{citation.source_id}] "
                f"{citation.page_title}{heading} ({citation.similarity:.2f})"
            )
            print(f"      {citation.page_url}")
    elif result.retrieved_chunks:
        top_similarity = result.retrieved_chunks[0].similarity
        print(f"(No citations; top retrieved similarity was {top_similarity:.2f})")


if __name__ == "__main__":
    main()
