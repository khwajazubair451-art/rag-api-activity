"""Pydantic schemas for the Mini RAG API."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    api_key_set: bool
    documents: int
    chunks: int
    chat_model: str
    embed_model: str


class DocumentInfo(BaseModel):
    """Metadata for an indexed document."""

    title: str
    chunks: int
    source_type: str


class DocumentsListResponse(BaseModel):
    """Response listing all indexed documents."""

    documents: list[DocumentInfo]
    total_documents: int
    total_chunks: int


class AskRequest(BaseModel):
    """Question request validated by Pydantic."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Question to answer using the indexed documents.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of top matching document chunks to retrieve.",
    )


class SourceChunk(BaseModel):
    """Retrieved document chunk returned as citation."""

    title: str
    chunk_index: int
    score: float
    snippet: str


class AskResponse(BaseModel):
    """RAG answer response with source citations."""

    question: str
    answer: str
    sources: list[SourceChunk]


class DocumentCreateRequest(BaseModel):
    """Request body for adding or replacing a text document."""

    title: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=5)


class DocumentCreateResponse(BaseModel):
    """Response after adding a document."""

    message: str
    title: str
    chunks_added: int
    total_chunks: int


class DeleteDocumentResponse(BaseModel):
    """Response after deleting a document."""

    message: str
    title: str
    chunks_removed: int
