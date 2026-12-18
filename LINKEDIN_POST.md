I built Horizon Guide AI, a RAG (Retrieval-Augmented Generation) assistant for prospective and current university students.

The problem: Students constantly search through scattered PDFs and web pages to find admission deadlines, scholarship eligibility, attendance rules, and refund timelines. This assistant answers those questions directly from official policy documents and shows the exact source excerpts behind every answer.

How it works: Documents are split into overlapping chunks and converted into vector embeddings using the Gemini API. When a user asks a question, the FastAPI backend uses NumPy cosine similarity to retrieve the most relevant chunks and prompts Gemini to answer strictly from those excerpts—refusing to guess if the answer isn't in the documents.

Tech stack:
- Backend: Python, FastAPI, Pydantic
- AI: Gemini API (gemini-embedding-001 + gemini-3.5-flash-lite), NumPy for vector search
- Frontend: HTML, CSS, JavaScript
- Testing: pytest (10 tests) and Postman
- Deployment: Railway (API) and Vercel (frontend)

What I learned: How CORS works in real cross-origin deployments—and why Pydantic validation + clean HTTP status codes (201, 400, 404, 422, 502) make debugging APIs in Postman and Swagger UI much faster.

Try it: https://rag-api-activity-frontend.vercel.app
API Docs: https://rag-api-activity-production.up.railway.app/docs
Code: https://github.com/khwajazubair451-art/rag-api-activity

Built during the AI Engineering Bootcamp at @atomcamp.

#FastAPI #RAG #GenerativeAI #Python #AIEngineering
