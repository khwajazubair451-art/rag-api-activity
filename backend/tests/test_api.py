"""Automated API tests for the Mini RAG API (run offline without a Gemini API key)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app, rag_store
from rag import GeminiServiceError


@pytest.fixture(autouse=True)
def reset_store_and_mock_gemini(monkeypatch: pytest.MonkeyPatch):
    """Isolate RAGStore state and mock Gemini embeddings/generation for deterministic offline tests."""
    rag_store.chunks = []
    rag_store.embeddings = None

    def fake_embed_texts(texts: list[str]) -> np.ndarray:
        vectors = []
        for idx, text in enumerate(texts):
            vec = np.zeros(8, dtype=np.float32)
            vec[idx % 8] = 1.0
            vec[(len(text)) % 8] += 0.5
            vec /= np.linalg.norm(vec)
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)

    def fake_generate_answer(question: str, retrieved) -> str:
        titles = ", ".join(sorted({chunk.title for chunk, _ in retrieved}))
        return f"Grounded answer based on [{titles}] for: {question}"

    monkeypatch.setattr(rag_store, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(rag_store, "generate_answer", fake_generate_answer)
    yield
    rag_store.chunks = []
    rag_store.embeddings = None


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "api_key_set" in data
    assert "chunks" in data
    assert "documents" in data


def test_list_documents_initially_empty():
    response = client.get("/documents")
    assert response.status_code == 200
    data = response.json()
    assert data["documents"] == []
    assert data["total_documents"] == 0
    assert data["total_chunks"] == 0


def test_create_document_and_list():
    payload = {
        "title": "campus-hours",
        "text": "The Horizon University Admissions Office is open Monday to Friday from 9 AM to 5 PM.",
    }
    res = client.post("/documents", json=payload)
    assert res.status_code == 201
    created = res.json()
    assert created["title"] == "campus-hours"
    assert created["chunks_added"] >= 1

    list_res = client.get("/documents")
    assert list_res.status_code == 200
    docs = list_res.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["title"] == "campus-hours"


def test_ask_returns_answer_and_sources():
    client.post(
        "/documents",
        json={
            "title": "refund-policy",
            "text": "Approved tuition card refunds are processed within 7 to 10 working days.",
        },
    )
    res = client.post("/ask", json={"question": "How long does a tuition refund take?", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert "refund-policy" in body["answer"]
    assert len(body["sources"]) == 1
    assert body["sources"][0]["title"] == "refund-policy"


def test_ask_validation_short_question_returns_422():
    res = client.post("/ask", json={"question": "hi", "top_k": 3})
    assert res.status_code == 422


def test_ask_without_documents_returns_400():
    res = client.post("/ask", json={"question": "What are the library hours?", "top_k": 3})
    assert res.status_code == 400


def test_ask_gemini_error_returns_502(monkeypatch: pytest.MonkeyPatch):
    client.post(
        "/documents",
        json={
            "title": "library",
            "text": "The Central Library is open Monday to Saturday from 8 AM to 10 PM.",
        },
    )

    def fail_generate(question: str, retrieved) -> str:
        raise GeminiServiceError("Simulated upstream failure")

    monkeypatch.setattr(rag_store, "generate_answer", fail_generate)
    res = client.post("/ask", json={"question": "When is the library open?", "top_k": 2})
    assert res.status_code == 502


def test_upload_txt_file_and_reject_image():
    ok_res = client.post(
        "/upload",
        files={"file": ("scholarships.txt", b"Dean's Merit Scholarship gives 100% tuition waiver.", "text/plain")},
    )
    assert ok_res.status_code == 201
    assert ok_res.json()["title"] == "scholarships"

    bad_res = client.post(
        "/upload",
        files={"file": ("photo.jpg", b"fake-jpeg-bytes", "image/jpeg")},
    )
    assert bad_res.status_code == 400


def test_delete_document_and_second_delete_returns_404():
    client.post(
        "/documents",
        json={"title": "temp-doc", "text": "Temporary notice about campus shuttle timings."},
    )
    del_res = client.delete("/documents/temp-doc")
    assert del_res.status_code == 200
    assert del_res.json()["chunks_removed"] >= 1

    not_found_res = client.delete("/documents/temp-doc")
    assert not_found_res.status_code == 404


def test_cors_headers_present():
    res = client.get("/health", headers={"Origin": "https://example.vercel.app"})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "*"
