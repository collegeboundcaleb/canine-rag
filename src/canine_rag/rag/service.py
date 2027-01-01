"""Coordinate retrieval, similarity filtering, and answer generation."""

import time
from collections.abc import Sequence
from typing import Protocol

from canine_rag.rag.generator import REFUSAL_MESSAGE, GenerationResult
from canine_rag.rag.models import RagAnswer, RetrievedChunk


class Retriever(Protocol):
    """Interface for retrieving chunks and their similarity scores."""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[RetrievedChunk]: ...


class AnswerGenerator(Protocol):
    """Interface for generating an answer from selected chunks."""

    def generate(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> GenerationResult: ...


class RagService:
    """Answer questions using injected retrieval and generation components."""

    def __init__(
        self,
        retriever: Retriever,
        generator: AnswerGenerator,
        top_k: int = 5,
        min_similarity: float = 0.35,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self._retriever = retriever
        self._generator = generator
        self._top_k = top_k
        self._min_similarity = min_similarity

    def ask(self, question: str) -> RagAnswer:
        """Retrieve sources, filter by similarity, and record the full result."""
        started = time.monotonic()
        cleaned_question = question.strip()
        retrieved: list[RetrievedChunk] = []
        if cleaned_question:
            # Keep raw scores for evaluation; filter locally before generation.
            retrieved = self._retriever.retrieve(
                cleaned_question, top_k=self._top_k, min_similarity=0.0
            )

        qualifying = [
            chunk for chunk in retrieved if chunk.similarity >= self._min_similarity
        ]
        if qualifying:
            result = self._generator.generate(cleaned_question, qualifying)
        else:
            # Blank questions and missing relevant sources need no model call.
            result = GenerationResult(REFUSAL_MESSAGE, False, ())

        return RagAnswer(
            question=cleaned_question,
            answer=result.answer,
            answered=result.answered,
            citations=result.citations,
            retrieved_chunks=tuple(retrieved),
            latency_ms=(time.monotonic() - started) * 1000,
        )
