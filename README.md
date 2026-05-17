# RAG Chem — Learning Project

A **minimal, beginner-friendly** Retrieval-Augmented Generation (RAG) demo for
chemistry-style queries (SMILES strings / chemistry text), built with:

- **FastAPI** (Python backend)
- **LangChain** + **ChromaDB** (vector database)
- **Ollama** (local LLM + embeddings — no cloud, no API keys)
- **React + Vite** (frontend)

The goal is to **understand how RAG works end-to-end**, not to build a
production system.

---

## 1. What is RAG? (Quick Concepts)

### Embeddings
An **embedding** is a list of numbers (a vector) that represents the *meaning*
of a piece of text. Similar texts produce similar vectors.

> Example: "aspirin" and "acetylsalicylic acid" will have nearby vectors.

### Vector Database
A **vector DB** (ChromaDB here) stores those vectors and lets you search by
*similarity* rather than exact keywords. Given a query vector, it returns the
top-K most similar stored vectors (and their original text).

### RAG Flow
```
User query
   │
   ▼
[1] Embed the query  ──►  vector
   │
   ▼
[2] Search vector DB ──►  top-K relevant documents (context)
   │
   ▼
[3] Build prompt = system + context + user query
   │
   ▼
[4] Send to local LLM (Ollama)
   │
   ▼
[5] Return generated answer
```

**Retrieval** = steps 1–2. **Generation** = steps 3–5.

---

## 2. Project Structure

```
rag_chem/
├── backend/
│   ├── app/
│   │   ├── api/routes.py         # FastAPI endpoints
│   │   ├── core/config.py        # env vars + settings
│   │   ├── models/schemas.py     # Pydantic request/response models
│   │   ├── services/
│   │   │   ├── embeddings.py     # Ollama embeddings wrapper
│   │   │   └── llm.py            # Ollama LLM wrapper
│   │   ├── rag/
│   │   │   ├── vector_store.py   # ChromaDB helpers
│   │   │   └── pipeline.py       # full RAG flow
│   │   └── main.py               # FastAPI app entrypoint
│   ├── data/sample_docs.json     # tiny sample chemistry dataset
│   ├── ingest.py                 # one-shot script to load data into ChromaDB
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/QueryBox.jsx
│   │   ├── components/ResponseBox.jsx
│   │   ├── services/api.js
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── README.md
```

---

## 3. Prerequisites

1. **Python 3.10+**
2. **Node.js 18+**
3. **Ollama** installed locally — https://ollama.com

Pull the models you want to use (one LLM + one embedding model):

```bash
ollama pull llama3.1:8b          # or: ollama pull deepseek-r1:8b
ollama pull nomic-embed-text     # or: ollama pull mxbai-embed-large
```

Make sure Ollama is running (it usually runs as a background service on
`http://localhost:11434`).

---

## 4. Backend Setup

```bash
cd backend  
`python -m venv .venv
`# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env          # (or: cp .env.example .env)
```

### Ingest sample data into ChromaDB

```bash
python ingest.py
```

This reads `data/sample_docs.json`, generates embeddings via Ollama, and stores
them in a local Chroma collection at `./chroma_db/`.

### Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for the auto-generated Swagger UI.

---

## 5. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

Type a SMILES string (e.g. `CC(=O)OC1=CC=CC=C1C(=O)O` for aspirin) or a
chemistry question (e.g. *"What is the use of caffeine?"*) and click **Ask**.

---

## 6. End-to-End Data Flow

1. User types text in the React `QueryBox`.
2. `axios` POSTs `{ query }` to `http://localhost:8000/api/query`.
3. FastAPI handler calls `rag.pipeline.answer(query)`:
   - `services/embeddings.py` turns the query into a vector via Ollama.
   - `rag/vector_store.py` asks ChromaDB for the top-K nearest documents.
   - `rag/pipeline.py` builds a prompt: *system instructions + retrieved
     context + user query*.
   - `services/llm.py` sends that prompt to Ollama's chat endpoint.
4. The generated text is returned as JSON and rendered in `ResponseBox`.

---

## 7. Where to Look in the Code

| Concept                 | File                                         |
|-------------------------|----------------------------------------------|
| Embeddings              | `backend/app/services/embeddings.py`         |
| Vector DB (Chroma)      | `backend/app/rag/vector_store.py`            |
| Retrieval               | `backend/app/rag/pipeline.py` (`retrieve`)   |
| Prompt building         | `backend/app/rag/pipeline.py` (`build_prompt`)|
| Generation (LLM call)   | `backend/app/services/llm.py`                |
| API endpoint            | `backend/app/api/routes.py`                  |
| Frontend API call       | `frontend/src/services/api.js`               |

Read those 7 files in order and you'll have a solid mental model of RAG.
