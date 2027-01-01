import math
from collections.abc import Sequence
from dataclasses import dataclass

from canine_rag.rag.models import RagAnswer


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    should_answer: bool
    expected_urls: tuple[str, ...] = ()
    category: str = ""


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    answer: RagAnswer
    recall_hit: bool | None
    reciprocal_rank: float | None
    refusal_correct: bool
    citations_valid: bool


@dataclass(frozen=True)
class EvalSummary:
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    recall_at_k: float
    mrr: float
    refusal_accuracy: float
    citation_validity_rate: float
    p50_latency_ms: float
    p95_latency_ms: float


def _normalize_url(url: str) -> str:
    return url.strip().rstrip("/").lower()


def percentile(values: Sequence[float], p: float) -> float:
    """Compute nearest-rank percentile (0 <= p <= 100); returns 0.0 for empty input."""
    if not values:
        return 0.0
    if not 0.0 <= p <= 100.0:
        raise ValueError("p must be between 0 and 100")
    ordered = sorted(values)
    index = max(0, math.ceil((p / 100.0) * len(ordered)) - 1)
    return ordered[index]


def score_case(case: EvalCase, answer: RagAnswer) -> CaseResult:
    refusal_correct = answer.answered == case.should_answer
    retrieved_urls = {
        _normalize_url(chunk.page_url) for chunk in answer.retrieved_chunks
    }
    if answer.answered:
        citations_valid = bool(answer.citations) and all(
            _normalize_url(citation.page_url) in retrieved_urls
            for citation in answer.citations
        )
    else:
        citations_valid = not answer.citations

    if not case.should_answer or not case.expected_urls:
        recall_hit = None
        reciprocal_rank = None
    else:
        expected = {_normalize_url(url) for url in case.expected_urls}
        recall_hit = False
        reciprocal_rank = 0.0
        for rank, chunk in enumerate(answer.retrieved_chunks, start=1):
            if _normalize_url(chunk.page_url) in expected:
                recall_hit = True
                reciprocal_rank = 1.0 / rank
                break

    return CaseResult(
        case=case,
        answer=answer,
        recall_hit=recall_hit,
        reciprocal_rank=reciprocal_rank,
        refusal_correct=refusal_correct,
        citations_valid=citations_valid,
    )


def summarize_results(results: Sequence[CaseResult]) -> EvalSummary:
    answerable = [result for result in results if result.case.should_answer]
    unanswerable = [result for result in results if not result.case.should_answer]
    recall_cases = [result for result in results if result.recall_hit is not None]
    recall_at_k = (
        sum(result.recall_hit is True for result in recall_cases) / len(recall_cases)
        if recall_cases
        else 0.0
    )
    mrr = (
        sum(result.reciprocal_rank or 0.0 for result in recall_cases)
        / len(recall_cases)
        if recall_cases
        else 0.0
    )
    refusal_accuracy = (
        sum(result.refusal_correct for result in results) / len(results)
        if results
        else 0.0
    )
    citation_validity_rate = (
        sum(result.citations_valid for result in results) / len(results)
        if results
        else 0.0
    )
    latencies = [result.answer.latency_ms for result in results]

    return EvalSummary(
        total_cases=len(results),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        recall_at_k=recall_at_k,
        mrr=mrr,
        refusal_accuracy=refusal_accuracy,
        citation_validity_rate=citation_validity_rate,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
    )
