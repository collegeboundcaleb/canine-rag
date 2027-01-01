"""Run the live RAG evaluation suite from the command line."""

import argparse
from pathlib import Path

from canine_rag.config import get_settings
from canine_rag.eval.runner import (
    format_report,
    load_eval_cases,
    run_evaluation,
    save_report,
)
from canine_rag.indexing.embedder import GeminiEmbedder
from canine_rag.rag.generator import GeminiGenerator
from canine_rag.rag.retriever import SupabaseRetriever
from canine_rag.rag.service import RagService

DEFAULT_DATASET = Path("src/canine_rag/eval/golden_set.json")


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("top-k must be positive")
    return result


def _similarity(value: str) -> float:
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise argparse.ArgumentTypeError("min-similarity must be between 0 and 1")
    return result


def main() -> None:
    # Accept reproducible experiment overrides while retaining configured defaults.
    parser = argparse.ArgumentParser(description="Run canine-rag evaluation suite")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the golden evaluation JSON dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the JSON evaluation artifact.",
    )
    parser.add_argument(
        "--top-k",
        type=_positive_int,
        default=None,
        help="Override rag_top_k.",
    )
    parser.add_argument(
        "--min-similarity",
        type=_similarity,
        default=None,
        help="Override rag_min_similarity.",
    )
    args = parser.parse_args()

    # Resolve configuration and credentials before constructing external clients.
    settings = get_settings()
    if not (
        settings.supabase_url
        and settings.supabase_service_key
        and settings.gemini_api_key
    ):
        raise SystemExit(
            "Missing SUPABASE_URL, SUPABASE_SERVICE_KEY, or GEMINI_API_KEY in .env"
        )

    top_k = args.top_k if args.top_k is not None else settings.rag_top_k
    min_similarity = (
        args.min_similarity
        if args.min_similarity is not None
        else settings.rag_min_similarity
    )

    # Wire the production retriever and generator through RagService.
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
        top_k=top_k,
        min_similarity=min_similarity,
    )

    # Score every case, print a readable summary, and optionally retain raw results.
    cases = load_eval_cases(args.dataset)
    results, summary = run_evaluation(cases, service)
    print(format_report(results, summary))

    if args.output is not None:
        metadata = {
            "dataset": str(args.dataset),
            "embedding_model": settings.embedding_model,
            "generation_model": settings.generation_model,
            "top_k": top_k,
            "min_similarity": min_similarity,
        }
        save_report(args.output, results, summary, metadata=metadata)
        print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
