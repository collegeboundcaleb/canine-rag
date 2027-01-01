"""Streamlit chat and evaluation interface for canine.org-grounded RAG."""

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st
from google.genai import errors
from streamlit.errors import StreamlitSecretNotFoundError

from canine_rag.config import get_settings
from canine_rag.indexing.embedder import GeminiEmbedder
from canine_rag.rag.generator import GeminiGenerator
from canine_rag.rag.models import Citation
from canine_rag.rag.retriever import SupabaseRetriever
from canine_rag.rag.service import RagService

st.set_page_config(
    page_title="Canine Companions Q&A",
    page_icon="🐕",
    layout="centered",
)

BASELINE_REPORT = Path("eval/results_baseline.json")
TUNED_REPORT = Path("eval/results_tuned.json")
EXAMPLE_QUESTIONS = (
    (
        "Puppy Raising",
        "How do I sign up to become a volunteer puppy raiser?",
    ),
    (
        "Service Dogs",
        "How much does a Canine Companions service dog cost?",
    ),
    (
        "Eligibility",
        "What is the minimum age for a child to receive a service dog?",
    ),
    (
        "Refusal Test",
        "What dosage of Benadryl should I give my dog?",
    ),
)
SECRET_KEYS = ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "GEMINI_API_KEY")


def _load_secrets_into_environment() -> None:
    """Use Streamlit secrets when local environment variables are absent."""
    for key in SECRET_KEYS:
        if os.environ.get(key):
            continue
        try:
            value = st.secrets.get(key)
        except StreamlitSecretNotFoundError:
            return
        if value is not None:
            os.environ[key] = str(value)


@st.cache_resource
def get_rag_service() -> RagService:
    """Build one cached RAG service from local or Streamlit configuration."""
    _load_secrets_into_environment()
    settings = get_settings()
    missing = [
        key
        for key, value in (
            ("SUPABASE_URL", settings.supabase_url),
            ("SUPABASE_SERVICE_KEY", settings.supabase_service_key),
            ("GEMINI_API_KEY", settings.gemini_api_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing required configuration: {', '.join(missing)}")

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
    return RagService(
        retriever=retriever,
        generator=generator,
        top_k=settings.rag_top_k,
        min_similarity=settings.rag_min_similarity,
    )


def _load_benchmark_reports() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load available baseline and tuned benchmark artifacts from disk."""

    def load(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    return load(BASELINE_REPORT), load(TUNED_REPORT)


def _new_message(
    role: str,
    content: str,
    *,
    citations: tuple[Citation, ...] = (),
    answered: bool = False,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Create the consistent message shape stored in Streamlit state."""
    return {
        "role": role,
        "content": content,
        "citations": citations,
        "answered": answered,
        "latency_ms": latency_ms,
    }


def _render_theme() -> None:
    """Load Poppins and apply the Canine Companions visual palette."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
        .stApp { background: #FFFFFF; color: #102A43; }
        .block-container { padding-top: 2rem; }
        .hero-banner {
            background: linear-gradient(120deg, #004B98 0%, #0073FF 100%);
            border-bottom: 6px solid #FFD200;
            border-radius: 22px;
            color: white;
            margin-bottom: 1.5rem;
            padding: 2rem 2.25rem 1.8rem;
            box-shadow: 0 14px 34px rgba(0, 75, 152, 0.2);
        }
        .hero-banner h1 { color: white; font-size: 2rem; margin: 0 0 .45rem; }
        .hero-banner p { color: #F0F6FF; margin: 0; max-width: 720px; }
        .answer-status {
            align-items: center;
            display: inline-flex;
            border-radius: 999px;
            font-size: .75rem;
            font-weight: 600;
            margin-right: .55rem;
            padding: .2rem .65rem;
        }
        .grounded { background: #DDF7EA; color: #087443; }
        .refused { background: #FFF2AD; color: #6B5200; }
        .similarity-pill {
            background: #E3EEFF;
            border-radius: 999px;
            color: #004B98;
            display: inline-block;
            font-size: .76rem;
            font-weight: 600;
            padding: .18rem .6rem;
        }
        .sidebar-disclaimer {
            background: #FFF8D8;
            border-left: 4px solid #FFD200;
            border-radius: 10px;
            padding: .8rem;
        }
        [data-testid="stSidebar"] { background: #FFFFFF; }
        .stButton > button { border-radius: 10px; border-color: #B8D4F5; }
        div[data-testid="stMetric"] { background: white; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero() -> None:
    """Render the branded page banner."""
    st.markdown(
        """
        <section class="hero-banner">
          <h1>🐾 Canine Companions Q&amp;A</h1>
          <p>Answers grounded exclusively in public canine.org pages, with
          verifiable source citations for every grounded response.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_citations(citations: tuple[Citation, ...]) -> None:
    """Render source metadata and snippets as bordered citation cards."""
    if not citations:
        return
    with st.expander(f"Verifiable citations ({len(citations)})"):
        for citation in citations:
            with st.container(border=True):
                heading = (
                    f" — {citation.section_heading}" if citation.section_heading else ""
                )
                st.markdown(f"[{citation.page_title}{heading}]({citation.page_url})")
                st.markdown(
                    f'<span class="similarity-pill">Similarity '
                    f"{citation.similarity:.2f}</span>",
                    unsafe_allow_html=True,
                )
                st.write(citation.snippet)


def _render_messages() -> None:
    """Replay the stored conversation in chronological order."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                status_class = "grounded" if message["answered"] else "refused"
                status_label = (
                    "Grounded Answer"
                    if message["answered"]
                    else "Out of Scope — Refused"
                )
                st.markdown(
                    f'<span class="answer-status {status_class}">'
                    f"{status_label}</span> "
                    f"<span>{message['latency_ms']:.0f} ms</span>",
                    unsafe_allow_html=True,
                )
                _render_citations(message["citations"])


def _ask_question(service: RagService, question: str) -> bool:
    """Ask one question and retain messages only after a successful call."""
    try:
        with st.spinner("Searching canine.org sources..."):
            result = service.ask(question)
    except errors.APIError as exc:
        if exc.code == 429:
            st.warning(
                "Gemini API quota is currently unavailable. Wait for the quota "
                "to reset or check your API plan, then try again."
            )
        elif exc.code is not None and exc.code >= 500:
            st.warning(
                "Gemini is temporarily unavailable due to a server error. "
                "Please try again shortly."
            )
        else:
            st.warning(f"Gemini could not complete the request: {exc}")
        return False

    st.session_state.messages.extend(
        (
            _new_message("user", question),
            _new_message(
                "assistant",
                result.answer,
                citations=result.citations,
                answered=result.answered,
                latency_ms=result.latency_ms,
            ),
        )
    )
    return True


def _render_starter_questions() -> str | None:
    """Render a two-by-two grid of directly clickable starter questions."""
    selected: str | None = None
    for row_index in range(2):
        columns = st.columns(2)
        for column_index, (category, question) in enumerate(
            EXAMPLE_QUESTIONS[row_index * 2 : row_index * 2 + 2]
        ):
            with columns[column_index]:
                if st.button(
                    f"**{category}**  \n{question}",
                    key=f"example-{row_index}-{column_index}",
                    width="stretch",
                ):
                    selected = question
    return selected


def _render_benchmarks() -> None:
    """Render benchmark metrics, case details, and selected run metadata."""
    baseline, tuned = _load_benchmark_reports()
    if baseline is None and tuned is None:
        st.info(
            "No evaluation artifacts are available yet. Run "
            "`scripts/run_eval.py` with `--output` to create one."
        )
        return

    report = tuned or baseline
    assert report is not None
    summary = report["summary"]
    comparison = baseline if baseline is not None and tuned is not None else None
    st.caption(
        "Showing tuned results" if tuned is not None else "Showing baseline results"
    )

    metrics = (
        ("Recall@k", "recall_at_k", "{:.1%}", False),
        ("MRR", "mrr", "{:.3f}", False),
        ("Refusal Accuracy", "refusal_accuracy", "{:.1%}", False),
        ("Citation Validity", "citation_validity_rate", "{:.1%}", False),
        ("P50 Latency", "p50_latency_ms", "{:.0f} ms", True),
        ("P95 Latency", "p95_latency_ms", "{:.0f} ms", True),
    )
    for row_index in range(2):
        columns = st.columns(3)
        for column, (label, key, value_format, lower_is_better) in zip(
            columns, metrics[row_index * 3 : row_index * 3 + 3], strict=True
        ):
            value = float(summary[key])
            delta = None
            if comparison is not None:
                delta_value = value - float(comparison["summary"][key])
                if key.endswith("latency_ms"):
                    delta = f"{delta_value:.0f} ms"
                elif key in {"mrr"}:
                    delta = f"{delta_value:+.3f}"
                else:
                    delta = f"{delta_value:+.1%}"
            with column:
                st.metric(
                    label,
                    value_format.format(value),
                    delta=delta,
                    delta_color="inverse" if lower_is_better else "normal",
                    border=True,
                )

    case_rows = [
        {
            "id": result["case"]["id"],
            "category": result["case"].get("category", ""),
            "should_answer": result["case"]["should_answer"],
            "answered": result["answer"]["answered"],
            "recall_hit": result["recall_hit"],
            "refusal_correct": result["refusal_correct"],
            "citations_valid": result["citations_valid"],
            "latency_ms": round(float(result["answer"]["latency_ms"]), 1),
        }
        for result in report.get("results", ())
    ]
    st.subheader("Case results")
    st.dataframe(case_rows, hide_index=True, width="stretch")
    st.subheader("Run metadata")
    st.json(report.get("metadata", {}))


def _render_sidebar() -> None:
    """Show active configuration, grounding disclaimer, and reset control."""
    settings = get_settings()
    with st.sidebar:
        st.header("RAG settings")
        st.markdown(f"**Embedding model**  \n`{settings.embedding_model}`")
        st.markdown(f"**Generation model**  \n`{settings.generation_model}`")
        st.markdown(f"**Top K**  \n`{settings.rag_top_k}`")
        st.markdown(f"**Minimum similarity**  \n`{settings.rag_min_similarity:.2f}`")
        st.markdown(
            """
            <div class="sidebar-disclaimer">
              <strong>Grounded answers only.</strong><br>
              Responses use public canine.org pages and may refuse medical,
              unrelated, or out-of-scope questions.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()


def main() -> None:
    """Render the branded chat and evaluation dashboard."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    _render_theme()
    _render_hero()
    _render_sidebar()
    view = st.segmented_control(
        "View",
        ("💬 Ask Canine.org", "📊 Evaluation Benchmarks"),
        selection_mode="single",
        default="💬 Ask Canine.org",
        label_visibility="collapsed",
    )

    if view == "💬 Ask Canine.org":
        try:
            service = get_rag_service()
        except RuntimeError as exc:
            st.error(str(exc))
        else:
            _render_messages()
            selected_question = None
            if not st.session_state.messages:
                selected_question = _render_starter_questions()
            entered_question = st.chat_input("Ask about Canine Companions")
            question = entered_question or selected_question
            if question and _ask_question(service, question):
                st.rerun()
    else:
        _render_benchmarks()


if __name__ == "__main__":
    main()
