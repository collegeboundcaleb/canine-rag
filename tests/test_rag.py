from canine_rag.rag.generator import (
    REFUSAL_MESSAGE,
    GenerationResult,
    build_citations,
    format_context,
)
from canine_rag.rag.models import Citation, RetrievedChunk
from canine_rag.rag.service import RagService


def chunk(
    chunk_id: int,
    *,
    similarity: float = 0.8,
    content: str = "Source content",
) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        page_url=f"https://canine.org/page-{chunk_id}",
        page_title=f"Page {chunk_id}",
        section_heading=f"Section {chunk_id}",
        content=content,
        similarity=similarity,
    )


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, int, float]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, top_k, min_similarity))
        return self.chunks


class FakeAnswerGenerator:
    def __init__(self, result: GenerationResult) -> None:
        self.result = result
        self.calls: list[tuple[str, list[RetrievedChunk]]] = []

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> GenerationResult:
        self.calls.append((question, list(chunks)))
        return self.result


def test_format_context_numbers_blocks_with_source_details() -> None:
    chunks = [chunk(10), chunk(20, content="Second source content")]

    context = format_context(chunks)

    assert context == (
        "[1]\n"
        "Title: Page 10\n"
        "Section: Section 10\n"
        "URL: https://canine.org/page-10\n"
        "Content:\nSource content\n\n"
        "[2]\n"
        "Title: Page 20\n"
        "Section: Section 20\n"
        "URL: https://canine.org/page-20\n"
        "Content:\nSecond source content"
    )


def test_build_citations_validates_ids_deduplicates_and_truncates() -> None:
    first = chunk(10, similarity=0.7, content="first source text")
    second = chunk(20, similarity=0.9, content="second source text")

    citations = build_citations(
        [2, 2, 0, -1, 99, 1],
        [first, second],
        max_snippet_chars=6,
    )

    assert citations == (
        Citation(
            source_id=2,
            page_url=second.page_url,
            page_title=second.page_title,
            section_heading=second.section_heading,
            snippet="second",
            similarity=0.9,
        ),
        Citation(
            source_id=1,
            page_url=first.page_url,
            page_title=first.page_title,
            section_heading=first.section_heading,
            snippet="first ",
            similarity=0.7,
        ),
    )


def test_ask_refuses_blank_question_without_external_work() -> None:
    retriever = FakeRetriever([chunk(1)])
    generator = FakeAnswerGenerator(
        GenerationResult("This should not be used", True, ())
    )
    service = RagService(retriever, generator)

    answer = service.ask(" \t ")

    assert retriever.calls == []
    assert generator.calls == []
    assert answer.question == ""
    assert answer.answer == REFUSAL_MESSAGE
    assert answer.answered is False
    assert answer.citations == ()
    assert answer.retrieved_chunks == ()
    assert answer.latency_ms >= 0


def test_ask_refuses_low_similarity_chunks_but_preserves_retrieval() -> None:
    retrieved = [chunk(1, similarity=0.1), chunk(2, similarity=0.49)]
    retriever = FakeRetriever(retrieved)
    generator = FakeAnswerGenerator(GenerationResult("unused", True, ()))
    service = RagService(
        retriever,
        generator,
        top_k=7,
        min_similarity=0.5,
    )

    answer = service.ask("  What is available?  ")

    assert retriever.calls == [("What is available?", 7, 0.0)]
    assert generator.calls == []
    assert answer.answer == REFUSAL_MESSAGE
    assert answer.answered is False
    assert answer.citations == ()
    assert answer.retrieved_chunks == tuple(retrieved)
    assert answer.latency_ms >= 0


def test_ask_generates_from_qualifying_chunks_and_returns_citations() -> None:
    low = chunk(1, similarity=0.49)
    high = chunk(2, similarity=0.5)
    highest = chunk(3, similarity=0.95)
    citation = Citation(
        source_id=1,
        page_url=high.page_url,
        page_title=high.page_title,
        section_heading=high.section_heading,
        snippet=high.content,
        similarity=high.similarity,
    )
    retriever = FakeRetriever([low, high, highest])
    generator = FakeAnswerGenerator(
        GenerationResult("The cited answer.", True, (citation,))
    )
    service = RagService(
        retriever,
        generator,
        top_k=3,
        min_similarity=0.5,
    )

    answer = service.ask("question")

    assert retriever.calls == [("question", 3, 0.0)]
    assert generator.calls == [("question", [high, highest])]
    assert answer.answer == "The cited answer."
    assert answer.answered is True
    assert answer.citations == (citation,)
    assert answer.retrieved_chunks == (low, high, highest)
    assert answer.latency_ms >= 0
