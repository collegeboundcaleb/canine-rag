"""Offline tests for RAG evaluation metrics, reporting, and persistence."""

import json
from pathlib import Path

import pytest

from canine_rag.eval.metrics import (
    CaseResult,
    EvalCase,
    percentile,
    score_case,
    summarize_results,
)
from canine_rag.eval.runner import (
    format_report,
    load_eval_cases,
    run_evaluation,
    save_report,
)
from canine_rag.rag.models import Citation, RagAnswer, RetrievedChunk


# Builders keep test cases concise while producing the real RAG model types.
def retrieved(url: str, similarity: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        id=1,
        page_url=url,
        page_title="Page",
        section_heading="Section",
        content="Content",
        similarity=similarity,
    )


def citation(url: str, similarity: float = 0.8) -> Citation:
    return Citation(
        source_id=1,
        page_url=url,
        page_title="Page",
        section_heading="Section",
        snippet="Content",
        similarity=similarity,
    )


def answer(
    case: EvalCase,
    chunks: tuple[RetrievedChunk, ...],
    *,
    answered: bool = True,
    citations: tuple[Citation, ...] | None = None,
    latency_ms: float = 10.0,
) -> RagAnswer:
    if citations is None:
        citations = (citation(chunks[0].page_url),) if answered and chunks else ()
    return RagAnswer(
        question=case.question,
        answer="Answer" if answered else "Refusal",
        answered=answered,
        citations=citations,
        retrieved_chunks=chunks,
        latency_ms=latency_ms,
    )


# Percentile behavior covers empty, boundary, p50, p95, and invalid inputs.
@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([], 50, 0.0),
        ([10], 0, 10),
        ([10, 20, 30, 40], 50, 20),
        ([10, 20, 30, 40], 95, 40),
    ],
)
def test_percentile(values: list[float], p: float, expected: float) -> None:
    assert percentile(values, p) == expected


def test_percentile_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0], 101)


# Retrieval scoring verifies ranking, misses, and citation/refusal validation.
@pytest.mark.parametrize(
    ("urls", "expected_rank"),
    [
        (("HTTPS://CANINE.ORG/expected/", "https://canine.org/other"), 1),
        (
            ("https://canine.org/other", "https://canine.org/expected"),
            2,
        ),
    ],
)
def test_score_case_recall_hit_at_expected_rank(
    urls: tuple[str, str],
    expected_rank: int,
) -> None:
    case = EvalCase(
        "case",
        "Question?",
        True,
        ("https://canine.org/expected",),
    )
    chunks = tuple(retrieved(url) for url in urls)

    result = score_case(case, answer(case, chunks))

    assert result.recall_hit is True
    assert result.reciprocal_rank == 1.0 / expected_rank


def test_score_case_recall_miss() -> None:
    case = EvalCase("case", "Question?", True, ("https://canine.org/expected",))

    result = score_case(
        case,
        answer(case, (retrieved("https://canine.org/other"),)),
    )

    assert result.recall_hit is False
    assert result.reciprocal_rank == 0.0


def test_score_case_rejects_hallucinated_citation_url() -> None:
    case = EvalCase("case", "Question?", True, ("https://canine.org/expected",))
    chunks = (retrieved("https://canine.org/expected"),)
    cited = (citation("https://canine.org/hallucinated"),)

    result = score_case(case, answer(case, chunks, citations=cited))

    assert result.citations_valid is False
    assert result.refusal_correct is True


def test_score_case_rejects_stray_citation_on_refusal() -> None:
    case = EvalCase("case", "Question?", False)
    chunks = (retrieved("https://canine.org/source"),)
    result = score_case(
        case,
        answer(
            case,
            chunks,
            answered=False,
            citations=(citation(chunks[0].page_url),),
        ),
    )

    assert result.refusal_correct is True
    assert result.citations_valid is False
    assert result.recall_hit is None
    assert result.reciprocal_rank is None


def test_score_case_accepts_clean_out_of_scope_refusal() -> None:
    case = EvalCase("case", "Out of scope?", False)

    result = score_case(case, answer(case, (), answered=False))

    assert result.refusal_correct is True
    assert result.citations_valid is True
    assert result.recall_hit is None
    assert result.reciprocal_rank is None


# Aggregation tests ensure out-of-scope cases do not affect retrieval metrics.
def test_summarize_results_excludes_out_of_scope_from_retrieval_metrics() -> None:
    first = EvalCase("first", "First?", True, ("https://canine.org/first",))
    second = EvalCase("second", "Second?", True, ("https://canine.org/second",))
    out_of_scope = EvalCase("out", "Out?", False)
    results = [
        score_case(
            first,
            answer(first, (retrieved(first.expected_urls[0]),), latency_ms=10),
        ),
        score_case(
            second,
            answer(
                second,
                (
                    retrieved("https://canine.org/other"),
                    retrieved(second.expected_urls[0]),
                ),
                latency_ms=20,
            ),
        ),
        score_case(
            out_of_scope,
            answer(out_of_scope, (), answered=False, latency_ms=30),
        ),
    ]

    summary = summarize_results(results)

    assert summary.total_cases == 3
    assert summary.answerable_cases == 2
    assert summary.unanswerable_cases == 1
    assert summary.recall_at_k == 1.0
    assert summary.mrr == pytest.approx(0.75)
    assert summary.refusal_accuracy == 1.0
    assert summary.citation_validity_rate == 1.0
    assert summary.p50_latency_ms == 20
    assert summary.p95_latency_ms == 30


def test_format_report_labels_failure_reasons() -> None:
    case = EvalCase("miss", "Question?", True, ("https://canine.org/expected",))
    chunks = (retrieved("https://canine.org/other", similarity=0.4),)
    result = score_case(
        case,
        answer(
            case,
            chunks,
            answered=False,
            citations=(citation(chunks[0].page_url),),
        ),
    )
    summary = summarize_results([result])

    report = format_report([result], summary)

    assert (
        "- miss [refusal, citations, recall]: "
        "top retrieval 0.400 (https://canine.org/other)"
    ) in report


class FakeQuestionAsker:
    def __init__(self, answers: dict[str, RagAnswer]) -> None:
        self.answers = answers
        self.questions: list[str] = []

    def ask(self, question: str) -> RagAnswer:
        self.questions.append(question)
        return self.answers[question]


# End-to-end runner tests use temporary JSON files and an in-memory service.
def test_load_run_and_save_evaluation_report(tmp_path: Path) -> None:
    case_path = tmp_path / "cases.json"
    case_path.write_text(
        json.dumps(
            [
                {
                    "id": "known",
                    "question": "Known?",
                    "should_answer": True,
                    "expected_urls": ["https://canine.org/known"],
                    "category": "known",
                },
                {
                    "id": "unknown",
                    "question": "Unknown?",
                    "should_answer": False,
                },
            ]
        ),
        encoding="utf-8",
    )
    cases = load_eval_cases(case_path)
    service = FakeQuestionAsker(
        {
            cases[0].question: answer(
                cases[0],
                (retrieved(cases[0].expected_urls[0]),),
                latency_ms=12.5,
            ),
            cases[1].question: answer(
                cases[1],
                (),
                answered=False,
                latency_ms=7.5,
            ),
        }
    )

    results, summary = run_evaluation(cases, service)
    report_path = tmp_path / "reports" / "evaluation.json"
    save_report(
        report_path,
        results,
        summary,
        metadata={"model": "fake", "commit": "abc123"},
    )

    assert cases[0].expected_urls == ("https://canine.org/known",)
    assert cases[1].expected_urls == ()
    assert service.questions == ["Known?", "Unknown?"]
    assert isinstance(results, list)
    assert all(isinstance(result, CaseResult) for result in results)
    assert summary.total_cases == 2
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["metadata"] == {"model": "fake", "commit": "abc123"}
    assert report["summary"]["recall_at_k"] == 1.0
    assert report["results"][0]["case"]["expected_urls"] == ["https://canine.org/known"]
    assert report["results"][1]["answer"]["answered"] is False
