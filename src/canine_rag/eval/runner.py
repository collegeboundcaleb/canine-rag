"""Load, execute, score, and persist offline RAG evaluation cases."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from canine_rag.eval.metrics import (
    CaseResult,
    EvalCase,
    EvalSummary,
    score_case,
    summarize_results,
)
from canine_rag.rag.models import RagAnswer


class QuestionAsker(Protocol):
    """Interface for services that answer evaluation questions."""

    def ask(self, question: str) -> RagAnswer: ...


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load evaluation cases from a JSON file."""
    # Convert JSON URL arrays to the tuple form used by EvalCase.
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalCase(
            id=item["id"],
            question=item["question"],
            should_answer=item["should_answer"],
            expected_urls=tuple(item.get("expected_urls", ())),
            category=item.get("category", ""),
        )
        for item in data
    ]


def run_evaluation(
    cases: Sequence[EvalCase],
    service: QuestionAsker,
) -> tuple[list[CaseResult], EvalSummary]:
    """Run and score all evaluation cases in order."""
    results = [score_case(case, service.ask(case.question)) for case in cases]
    return results, summarize_results(results)


def format_report(results: Sequence[CaseResult], summary: EvalSummary) -> str:
    """Format a human-readable evaluation report."""
    # Start with aggregate metrics before listing case-level failures.
    lines = [
        "RAG Evaluation Report",
        f"Total cases: {summary.total_cases}",
        f"Answerable cases: {summary.answerable_cases}",
        f"Unanswerable cases: {summary.unanswerable_cases}",
        f"Recall@k: {summary.recall_at_k:.3f}",
        f"MRR: {summary.mrr:.3f}",
        f"Refusal accuracy: {summary.refusal_accuracy:.3f}",
        f"Citation validity rate: {summary.citation_validity_rate:.3f}",
        f"P50 latency: {summary.p50_latency_ms:.1f} ms",
        f"P95 latency: {summary.p95_latency_ms:.1f} ms",
    ]
    failures = [
        result
        for result in results
        if not result.refusal_correct
        or not result.citations_valid
        or result.recall_hit is False
    ]
    if not failures:
        lines.append("Failing cases: none")
        return "\n".join(lines)

    lines.append("Failing cases:")
    for result in failures:
        # Label each failed check and retain the strongest retrieval evidence.
        reasons = [
            name
            for name, failed in (
                ("refusal", not result.refusal_correct),
                ("citations", not result.citations_valid),
                ("recall", result.recall_hit is False),
            )
            if failed
        ]
        if result.answer.retrieved_chunks:
            top = result.answer.retrieved_chunks[0]
            retrieval = f"{top.similarity:.3f} ({top.page_url})"
        else:
            retrieval = "n/a (no retrieved chunks)"
        lines.append(
            f"- {result.case.id} [{', '.join(reasons)}]: top retrieval {retrieval}"
        )
    return "\n".join(lines)


def save_report(
    path: Path,
    results: Sequence[CaseResult],
    summary: EvalSummary,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write evaluation results and summary as formatted JSON."""
    # Dataclasses keep the JSON schema aligned with the in-memory result types.
    report = {
        "metadata": metadata or {},
        "summary": asdict(summary),
        "results": [asdict(result) for result in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
