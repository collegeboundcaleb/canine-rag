from google import genai
from google.genai import errors, types
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from canine_rag.processing.chunker import TextChunk


def _is_retryable(exc: BaseException) -> bool:
    """Retry rate limits and server errors, but not other API or client errors."""
    return (
        isinstance(exc, errors.APIError)
        and exc.code is not None
        and (exc.code == 429 or exc.code >= 500)
    )


class GeminiEmbedder:
    """Generate embeddings for document chunks and search queries."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-2",
        dimensions: int = 768,
        batch_size: int = 50,
        max_retries: int = 3,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._max_retries = max_retries

    @staticmethod
    def format_chunk_for_embedding(chunk: TextChunk) -> str:
        """Include page and section context before the chunk's text."""
        parts = [chunk.page_title]
        if chunk.section_heading.strip():
            parts.append(chunk.section_heading)
        parts.append(chunk.content)
        return "\n\n".join(parts)

    def _embed(self, contents: str | list[str], expected_count: int) -> list[list[float]]:
        """Call Gemini with retries and verify one non-empty vector per input."""
        # Separate Content objects prevent Gemini from aggregating a batch.
        payload = (
            [types.Content(parts=[types.Part.from_text(text=text)]) for text in contents]
            if isinstance(contents, list)
            else contents
        )
        retrying = Retrying(
            retry=retry_if_exception(_is_retryable),
            # max_retries counts retries after the initial request.
            stop=stop_after_attempt(self._max_retries + 1),
            wait=wait_exponential_jitter(),
            reraise=True,
        )
        response = retrying(
            self._client.models.embed_content,
            model=self._model,
            contents=payload,
            config=types.EmbedContentConfig(output_dimensionality=self._dimensions),
        )
        # A missing or extra vector would misalign chunks and embeddings.
        if response.embeddings is None or len(response.embeddings) != expected_count:
            raise ValueError("Gemini returned an unexpected number of embeddings")
        vectors: list[list[float]] = []
        for embedding in response.embeddings:
            if not embedding.values:
                raise ValueError("Gemini returned an empty embedding")
            vectors.append(embedding.values)
        return vectors

    def embed_chunks(self, chunks: list[TextChunk]) -> list[list[float]]:
        """Embed chunks in batches while preserving their input order."""
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start : start + self._batch_size]
            contents = [self.format_chunk_for_embedding(chunk) for chunk in batch]
            vectors.extend(self._embed(contents, len(batch)))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query using the same model and dimensions."""
        return self._embed(query, 1)[0]
