"""FastAPI application exposing the Mini RAG API endpoints."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from rag import GeminiServiceError, RAGStore, extract_text_from_bytes
from schemas import (
    AskRequest,
    AskResponse,
    DeleteDocumentResponse,
    DocumentCreateRequest,
    DocumentCreateResponse,
    DocumentInfo,
    DocumentsListResponse,
    HealthResponse,
    SourceChunk,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

load_dotenv(BASE_DIR / ".env")

logging.basicConfig(level=logging.INFO)
rag_store = RAGStore()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load and index sample documents from data/ on startup."""
    rag_store.load_directory(DATA_DIR)
    yield


app = FastAPI(
    title="Horizon University RAG API",
    description="FastAPI + Gemini RAG backend that answers questions from indexed documents with citations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Info"])
def root() -> dict[str, str]:
    """Basic service banner pointing to interactive docs."""
    return {
        "message": "Horizon University RAG API is running.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Return service status, API key presence, and indexed chunk count."""
    docs = rag_store.list_documents()
    return HealthResponse(
        status="ok",
        api_key_set=rag_store.api_key_set,
        documents=len(docs),
        chunks=len(rag_store.chunks),
        chat_model=rag_store.chat_model,
        embed_model=rag_store.embed_model,
    )


@app.get("/documents", response_model=DocumentsListResponse, tags=["Documents"])
def list_documents() -> DocumentsListResponse:
    """List all indexed documents and their chunk counts."""
    docs = [DocumentInfo(**item) for item in rag_store.list_documents()]
    return DocumentsListResponse(
        documents=docs,
        total_documents=len(docs),
        total_chunks=len(rag_store.chunks),
    )


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask_question(payload: AskRequest) -> AskResponse:
    """Answer a question using vector search over indexed documents plus Gemini."""
    try:
        answer, retrieved = rag_store.answer_question(payload.question, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    sources = [
        SourceChunk(
            title=chunk.title,
            chunk_index=chunk.chunk_index,
            score=round(score, 4),
            snippet=chunk.text[:280] + ("..." if len(chunk.text) > 280 else ""),
        )
        for chunk, score in retrieved
    ]
    return AskResponse(question=payload.question, answer=answer, sources=sources)


@app.post(
    "/documents",
    response_model=DocumentCreateResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
)
def create_document(payload: DocumentCreateRequest) -> DocumentCreateResponse:
    """Add or update a text document in the vector store."""
    try:
        added = rag_store.add_document(title=payload.title, text=payload.text, source_type="json")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return DocumentCreateResponse(
        message="Document indexed successfully.",
        title=payload.title.strip(),
        chunks_added=added,
        total_chunks=len(rag_store.chunks),
    )


@app.post(
    "/upload",
    response_model=DocumentCreateResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
)
async def upload_document(file: UploadFile = File(...)) -> DocumentCreateResponse:
    """Upload a .txt, .md, or .pdf file and index its contents."""
    filename = file.filename or "uploaded.txt"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    try:
        text, source_type = extract_text_from_bytes(filename, content)
        title = Path(filename).stem
        added = rag_store.add_document(title=title, text=text, source_type=source_type)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return DocumentCreateResponse(
        message=f"Uploaded and indexed '{filename}'.",
        title=title,
        chunks_added=added,
        total_chunks=len(rag_store.chunks),
    )


@app.delete("/documents/{title}", response_model=DeleteDocumentResponse, tags=["Documents"])
def remove_document(title: str) -> DeleteDocumentResponse:
    """Remove all indexed chunks belonging to a document title."""
    removed = rag_store.delete_document(title)
    if removed == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{title}' not found.",
        )
    return DeleteDocumentResponse(
        message=f"Deleted document '{title}'.",
        title=title,
        chunks_removed=removed,
    )
