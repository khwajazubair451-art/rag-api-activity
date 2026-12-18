# Horizon University RAG Assistant (FastAPI + Gemini)

A Retrieval-Augmented Generation (RAG) web application that answers questions about Horizon University's admissions FAQ and academic policies, returning grounded answers with exact source chunk citations.

## Tech Stack
- **Backend:** Python 3.11, FastAPI, Pydantic v2, Uvicorn
- **AI & Search:** Google Gemini API (`gemini-embedding-001` for embeddings, `gemini-3.5-flash-lite` for answer generation), NumPy cosine similarity vector search, `pypdf` for PDF ingestion
- **Frontend:** Single-file responsive HTML, CSS, and Vanilla JavaScript
- **Testing:** `pytest` (10 offline automated tests) & Postman Collection v2.1
- **Deployment:** Railway (backend API) & Vercel / Netlify (frontend)

## Project Structure
```text
rag-api-activity/
├── backend/
│   ├── main.py                  # FastAPI app, CORS, and REST endpoints
│   ├── rag.py                   # Chunking, Gemini embeddings, NumPy search, generation
│   ├── schemas.py               # Pydantic request/response models
│   ├── data/                    # Markdown knowledge base loaded at startup
│   ├── tests/test_api.py        # 10 automated pytest tests (no API key required)
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   └── .env.example
├── frontend/
│   └── index.html               # Single-file web UI
├── Mini-RAG-API.postman_collection.json
├── LINKEDIN_POST.md
└── README.md
```

## API Endpoints
- `GET /health` — Service status, `api_key_set`, document count, chunk count
- `GET /documents` — List all indexed documents
- `POST /ask` — Ask a question (`{"question": "...", "top_k": 3}`) and get an answer with sources
- `POST /documents` — Add or update a document via JSON (`{"title": "...", "text": "..."}`)
- `POST /upload` — Upload a `.txt`, `.md`, or `.pdf` file (`multipart/form-data`)
- `DELETE /documents/{title}` — Delete an indexed document by title

## Run Locally

### 1. Backend setup
```powershell
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
```
Open `backend/.env` and replace `paste-your-key-here` with your Gemini API key from Google AI Studio.

### 2. Run automated tests
```powershell
pytest -v
```

### 3. Start the FastAPI server
```powershell
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs to test endpoints in Swagger UI.

### 4. Open the frontend
Open `frontend/index.html` in your browser. It connects to `http://127.0.0.1:8000` by default.

## Deployment Summary
1. **GitHub:** Push the `rag-api-activity` repository to GitHub (verify `.env` is excluded by `.gitignore`).
2. **Railway (Backend):**
   - Create a project from the GitHub repo.
   - Set **Root Directory** to `backend`.
   - Set **Custom Start Command** to `uvicorn main:app --host 0.0.0.0 --port $PORT`.
   - Add `GEMINI_API_KEY` (and optional `CHAT_MODEL`, `EMBED_MODEL`) in **Variables**.
   - Generate a public domain under **Settings > Networking**.
3. **Vercel or Netlify (Frontend):**
   - Update `const API_URL` in `frontend/index.html` to your Railway URL (no trailing slash), commit, and push.
   - Deploy `frontend` on Vercel (`Framework Preset: Other`, `Root Directory: frontend`) or Netlify (`app.netlify.com/drop`).
