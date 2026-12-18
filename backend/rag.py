"""RAG engine: document loading, chunking, Gemini embeddings, NumPy search, and generation."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import logging
import os
from pathlib import Path
import re

from google import genai
import numpy as np
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


class GeminiServiceError(Exception):
    """Raised when an upstream Gemini API call fails or is unavailable."""


@dataclass
class ChunkRecord:
    """Single indexed text chunk belonging to a document."""

    title: str
    chunk_index: int
    text: str
    source_type: str


def chunk_text(text: str, chunk_size: int = 650, overlap: int = 100) -> list[str]:
    """Split text into overlapping character chunks aligned on whitespace boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_limit = len(cleaned)
    while start < step_limit:
        end = min(start + chunk_size, step_limit)
        if end < step_limit:
            # Prefer breaking on a newline or space near the end of the window
            newline_pos = cleaned.rfind("\n", start + chunk_size // 2, end)
            space_pos = cleaned.rfind(" ", start + chunk_size // 2, end)
            split_pos = max(newline_pos, space_pos)
            if split_pos > start:
                end = split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= step_limit:
            break
        start = max(end - overlap, start + 1)

    return chunks


def extract_text_from_bytes(filename: str, content: bytes) -> tuple[str, str]:
    """Extract plain text and source type from supported file bytes (.txt, .md, .pdf)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Only .txt, .md, and .pdf files are allowed."
        )

    if ext in {".txt", ".md"}:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        return text, ext.lstrip(".")

    reader = PdfReader(BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip(), "pdf"


class RAGStore:
    """In-memory vector store and RAG pipeline backed by Gemini and NumPy."""

    def __init__(self) -> None:
        self.chunks: list[ChunkRecord] = []
        self.embeddings: np.ndarray | None = None

    @property
    def api_key(self) -> str:
        return os.getenv("GEMINI_API_KEY", "").strip()

    @property
    def api_key_set(self) -> bool:
        key = self.api_key
        return bool(key) and key != "paste-your-key-here"

    @property
    def chat_model(self) -> str:
        return os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    @property
    def embed_model(self) -> str:
        return os.getenv("EMBED_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"

    def _get_client(self) -> genai.Client:
        if not self.api_key_set:
            raise GeminiServiceError(
                "GEMINI_API_KEY is not configured. Set it in backend/.env or environment variables."
            )
        return genai.Client(api_key=self.api_key)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Compute L2-normalized embedding vectors for a list of strings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        client = self._get_client()
        try:
            response = client.models.embed_content(
                model=self.embed_model,
                contents=texts,
            )
            vectors = np.array([item.values for item in response.embeddings], dtype=np.float32)
        except Exception as exc:
            raise GeminiServiceError(f"Gemini embedding request failed: {exc}") from exc

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    def generate_answer(self, question: str, retrieved: list[tuple[ChunkRecord, float]]) -> str:
        """Generate an answer grounded exclusively in the retrieved document chunks."""
        client = self._get_client()
        context_blocks = [
            f"[Source: {chunk.title} | Chunk {chunk.chunk_index}]\n{chunk.text}"
            for chunk, _ in retrieved
        ]
        context_text = "\n\n---\n\n".join(context_blocks)
        prompt = (
            "You are a helpful document Q&A assistant. Answer the user's question using ONLY "
            "the provided context excerpts. Cite the source document title in your answer. "
            "If the answer is not present in the context, clearly state that the documents do not "
            "contain that information instead of guessing.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )
        try:
            response = client.models.generate_content(
                model=self.chat_model,
                contents=prompt,
            )
        except Exception as exc:
            raise GeminiServiceError(f"Gemini generation request failed: {exc}") from exc

        answer = (response.text or "").strip()
        if not answer:
            raise GeminiServiceError("Gemini returned an empty response.")
        return answer

    def add_document(self, title: str, text: str, source_type: str = "text") -> int:
        """Chunk, embed, and store a document (replacing any existing document with the same title)."""
        clean_title = title.strip()
        pieces = chunk_text(text)
        if not pieces:
            raise ValueError("Document text is empty after cleanup.")

        new_vectors = self.embed_texts(pieces)

        # Remove existing chunks for this title only after embedding succeeds
        if any(c.title == clean_title for c in self.chunks):
            self.delete_document(clean_title)

        start_records = [
            ChunkRecord(
                title=clean_title,
                chunk_index=idx,
                text=piece,
                source_type=source_type,
            )
            for idx, piece in enumerate(pieces)
        ]
        self.chunks.extend(start_records)

        if self.embeddings is None or self.embeddings.size == 0:
            self.embeddings = new_vectors
        else:
            self.embeddings = np.vstack([self.embeddings, new_vectors])

        return len(start_records)

    def delete_document(self, title: str) -> int:
        """Delete all chunks belonging to the given document title."""
        clean_title = title.strip()
        keep_indices = [i for i, chunk in enumerate(self.chunks) if chunk.title != clean_title]
        removed = len(self.chunks) - len(keep_indices)
        if removed == 0:
            return 0

        self.chunks = [self.chunks[i] for i in keep_indices]
        if self.embeddings is not None and self.embeddings.size > 0:
            if keep_indices:
                self.embeddings = self.embeddings[keep_indices]
            else:
                self.embeddings = None
        return removed

    def list_documents(self) -> list[dict[str, object]]:
        """Summarize indexed documents with chunk counts and source types."""
        summary: dict[str, dict[str, object]] = {}
        for chunk in self.chunks:
            if chunk.title not in summary:
                summary[chunk.title] = {
                    "title": chunk.title,
                    "chunks": 0,
                    "source_type": chunk.source_type,
                }
            summary[chunk.title]["chunks"] = int(summary[chunk.title]["chunks"]) + 1
        return list(summary.values())

    def search(self, question: str, top_k: int = 3) -> list[tuple[ChunkRecord, float]]:
        """Return the top-k most similar chunks and their cosine similarity scores."""
        if not self.chunks or self.embeddings is None or self.embeddings.size == 0:
            return []

        query_vec = self.embed_texts([question])[0]
        scores = self.embeddings @ query_vec
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self.chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    def answer_question(self, question: str, top_k: int = 3) -> tuple[str, list[tuple[ChunkRecord, float]]]:
        """Retrieve relevant chunks and generate a grounded answer."""
        if not self.chunks:
            raise ValueError("No documents are indexed yet. Upload or add a document first.")

        retrieved = self.search(question, top_k=top_k)
        answer = self.generate_answer(question, retrieved)
        return answer, retrieved

    def load_directory(self, data_dir: Path) -> int:
        """Load and index all supported documents in data_dir at startup."""
        self.chunks = []
        self.embeddings = None

        if not data_dir.exists():
            logger.warning("Data directory %s does not exist.", data_dir)
            return 0

        files = sorted(
            p for p in data_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            logger.info("No documents found in %s.", data_dir)
            return 0

        if not self.api_key_set:
            logger.warning(
                "GEMINI_API_KEY not set; skipping startup embeddings for %d file(s).",
                len(files),
            )
            return 0

        pending_records: list[ChunkRecord] = []
        for path in files:
            try:
                raw_bytes = path.read_bytes()
                text, source_type = extract_text_from_bytes(path.name, raw_bytes)
                pieces = chunk_text(text)
                for idx, piece in enumerate(pieces):
                    pending_records.append(
                        ChunkRecord(
                            title=path.stem,
                            chunk_index=idx,
                            text=piece,
                            source_type=source_type,
                        )
                    )
            except Exception as exc:
                logger.error("Failed reading %s: %s", path.name, exc)

        if not pending_records:
            return 0

        try:
            vectors = self.embed_texts([r.text for r in pending_records])
        except GeminiServiceError as exc:
            logger.error("Startup embedding failed: %s", exc)
            return 0

        self.chunks = pending_records
        self.embeddings = vectors
        logger.info("Loaded %d chunks from %s/.", len(self.chunks), data_dir.name)
        return len(self.chunks)
