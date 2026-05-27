# LearningRAG.md

A friendly, code-anchored walkthrough of this project — written for a
**React developer with beginner Python knowledge**. Goal: by the end of
this file you should understand *exactly* what every folder and file
does, and how a single user query travels through the system.

---

## 1. The 60-second mental model

A normal LLM (like Llama 3) is a "function" you give text to and it
gives text back. It only knows what it learned during training — not
your private data.

**RAG (Retrieval-Augmented Generation)** is a small trick to fix that:

1. Store your private knowledge as **vectors** in a **vector DB**.
2. When the user asks a question, **find** the most relevant pieces.
3. **Paste** them into the prompt before asking the LLM.

That's it. No fine-tuning, no training. Just smarter prompting.

```
                                 ┌──────────────┐
   user query  ──►  embed  ──►   │   Vector DB  │
                                 │  (ChromaDB)  │
                     ┌───────────┤  similarity  │
                     │ top-K     │   search     │
                     ▼ docs      └──────────────┘
              ┌──────────────┐
              │   Build      │
              │   prompt     │
              └──────┬───────┘
                     ▼
              ┌──────────────┐
              │  Ollama LLM  │  ──►  answer text  ──►  React UI
              └──────────────┘
```

---

## 2. The vocabulary you must internalise

| Term            | Plain-English meaning                                                                                  |
|-----------------|--------------------------------------------------------------------------------------------------------|
| **LLM**         | "Large Language Model" — Llama 3, DeepSeek, etc. Takes a string, returns a string.                     |
| **Ollama**      | A local app that runs LLMs on your laptop. Listens on `http://localhost:11434`.                        |
| **Embedding**   | A list of ~768 numbers that represents the *meaning* of a piece of text.                               |
| **Embedder**    | The model that produces embeddings (`nomic-embed-text`). Different from the chat LLM.                  |
| **Vector**      | Just another word for "embedding" / "list of floats".                                                  |
| **Vector DB**   | Database that stores vectors and supports "find the K most similar to this one" queries. We use Chroma.|
| **Collection** | Inside Chroma, a "table" of vectors (`chem_docs` here).                                                 |
| **Distance**    | How far apart two vectors are. Smaller = more similar (we use cosine distance).                        |
| **Top-K**       | "Give me the K nearest items." We use K=3 by default (`TOP_K` in `.env`).                              |
| **Context**     | The retrieved docs we paste into the LLM prompt.                                                       |
| **Prompt**      | The full text we send to the LLM (system instructions + context + user question).                     |
| **Hallucination**| When the LLM makes things up. RAG reduces this by giving it real source text.                         |
| **Ingestion**   | One-time step: read your data → embed → store in vector DB.                                            |
| **Retrieval**   | At query time: embed the query → search vector DB → get top-K docs.                                    |
| **Generation**  | At query time: feed prompt+context into LLM → get answer.                                              |

---

## 3. The folder map (with what gets created when)

```
rag_chem/
├── backend/
│   ├── app/                     ◄── Python package (each folder has __init__.py)
│   │   ├── main.py              ◄── ENTRYPOINT — uvicorn loads `app` from here
│   │   ├── core/config.py       ◄── reads .env into a Settings object
│   │   ├── models/schemas.py    ◄── Pydantic request/response shapes
│   │   ├── api/routes.py        ◄── HTTP layer (just /api/health and /api/query)
│   │   ├── services/
│   │   │   ├── embeddings.py    ◄── text → vector (Ollama)
│   │   │   └── llm.py           ◄── prompt → answer (Ollama)
│   │   └── rag/
│   │       ├── vector_store.py  ◄── thin Chroma wrapper
│   │       └── pipeline.py      ◄── retrieve → build prompt → generate
│   ├── data/
│   │   └── sample_docs.json     ◄── the knowledge base (you ship this)
│   ├── ingest.py                ◄── run once: load JSON into Chroma
│   ├── requirements.txt
│   ├── .env.example             ◄── copy to .env
│   ├── .env                     ◄── *created by you*  (your config)
│   └── chroma_db/               ◄── *created by Chroma* the first time
│       ├── chroma.sqlite3       ◄── metadata + documents
│       └── <uuid>/              ◄── HNSW index files (binary)
└── frontend/  (React app)
```

### Where do `chroma_db/` and `data/` come from?

- **`backend/data/`** is **created by you / shipped with the repo**. It's
  just a folder containing `sample_docs.json`. Nothing magical — it's
  raw input data.
- **`backend/chroma_db/`** is **auto-created by ChromaDB the first time
  any code calls `chromadb.PersistentClient(path="./chroma_db")`** (see
  `app/rag/vector_store.py`). The first time that happens is when you
  run `python ingest.py`. Inside it Chroma stores:
    - a `chroma.sqlite3` file (rows: id, document, metadata),
    - one or more subfolders containing the **HNSW** vector index
      (HNSW = Hierarchical Navigable Small World — the algorithm Chroma
      uses for fast nearest-neighbor search).
  You can safely delete the whole folder; just re-run `ingest.py`.

---

## 4. Which file is the entrypoint?

**`backend/app/main.py`**.

When you run:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

`uvicorn` does two things:

1. Imports the Python module `app.main` (i.e. `backend/app/main.py`).
2. Looks for a variable called `app` inside it (the FastAPI instance).
3. Serves it as a web server on port 8000.

So `main.py` is "where the program starts" from the API's perspective.
The other entrypoint is `ingest.py` (a one-shot script you run manually
before the API).

---

## 5. End-to-end trace of one query

Let's follow what happens when you type **"What is aspirin used for?"**
in the React UI and click **Ask**.

### Step 0 — One-time setup (already done before this query)

You ran `python ingest.py`. That:

1. Read `backend/data/sample_docs.json` (12 chemistry docs).
2. Called `embed_texts(...)` (in `app/services/embeddings.py`) which
   asked Ollama to embed each doc. Ollama returned 12 vectors.
3. Called `add_documents(...)` (in `app/rag/vector_store.py`) which
   wrote them into `backend/chroma_db/`.

Now the DB has 12 rows like:

```
id         | embedding (768 floats)         | document                        | metadata
"aspirin"  | [0.12, -0.04, 0.88, ...]       | "Aspirin (acetylsalicylic ..."  | {name: "Aspirin", ...}
"caffeine" | [-0.21, 0.55, 0.04, ...]       | "Caffeine SMILES: CN1C=NC2..."  | {name: "Caffeine", ...}
...
```

### Step 1 — Frontend sends the query

`frontend/src/services/api.js` does:

```js
axios.post("http://localhost:8000/api/query", { query: "What is aspirin used for?" })
```

### Step 2 — FastAPI receives it

`app/main.py` -> `app/api/routes.py::query()` is called.
Pydantic validates the body shape and the function calls
`rag_answer("What is aspirin used for?")`.

### Step 3 — RAG pipeline kicks in (`app/rag/pipeline.py`)

#### 3a. `retrieve(query)`
- Calls `embed_query("What is aspirin used for?")` ->
  Ollama returns a 768-float vector.
- Calls `similarity_search(vector, top_k=3)` -> Chroma scans its index
  and returns the 3 closest stored documents. Most likely:
    1. the "aspirin" doc (closest)
    2. the "ibuprofen" doc (NSAID — semantically related)
    3. maybe "paracetamol"

#### 3b. `build_prompt(query, docs)`
Produces a string that looks like:

```
You are a helpful chemistry assistant. Answer the user's question using
ONLY the context provided below. If the context is not enough, say you
don't know. Keep the answer concise and clear.

=== Context ===
[Doc 1] Aspirin (acetylsalicylic acid) SMILES: CC(=O)OC1=CC=CC=C1C(=O)O.
It is a non-steroidal anti-inflammatory drug (NSAID) used to reduce pain,
fever, and inflammation. ...

[Doc 2] Ibuprofen SMILES: CC(C)CC1=CC=C(C=C1)C(C)C(=O)O. An NSAID used
for treating pain, fever, and inflammation. ...

[Doc 3] Paracetamol (acetaminophen) SMILES: CC(=O)NC1=CC=C(C=C1)O. ...

=== Question ===
What is aspirin used for?

=== Answer ===
```

#### 3c. `generate(prompt)`
Sends that big string to Ollama (`llama3.1:8b`). The model continues
writing after `=== Answer ===` and we get something like:

```
Aspirin is used to reduce pain, fever, and inflammation. It is a
non-steroidal anti-inflammatory drug (NSAID); low doses are also used
to prevent blood clots and lower the risk of heart attack.
```

### Step 4 — Response goes back

`routes.py` wraps `{ answer, retrieved }` into a `QueryResponse`. FastAPI
serializes to JSON. Axios resolves. React `App.jsx` renders the answer
plus the 3 source docs.

---

## 6. Why each piece of code exists

| Question                                   | Answer                                                      |
|--------------------------------------------|-------------------------------------------------------------|
| Why split `services/` from `rag/`?         | `services/` = "talk to external thing" (Ollama). `rag/` = "domain logic of RAG". Lets you swap Ollama for OpenAI later by editing only `services/`. |
| Why `lru_cache` on `get_client()`?         | Re-creating the Chroma client on every request would be slow and would open many file handles. We want one per process. |
| Why `upsert` instead of `insert`?          | So re-running `ingest.py` is safe — it overwrites by id rather than failing on duplicates. |
| Why `embed_query` vs `embed_documents`?    | Some embedding models add a different prefix internally for queries vs documents. Using both methods lets the model do its best. |
| Why send the docs back to the frontend?    | So you can SEE which sources the LLM used. Great for debugging — if the answer is wrong, was it bad retrieval or bad generation? |
| Why temperature=0.2 in `llm.py`?           | RAG benefits from "boring, factual" answers grounded in context. Higher temps invent things. |
| Why CORS in `main.py`?                     | Browsers block JS from calling a different host:port unless the server explicitly allows it. |
| Why `.env` instead of hardcoded values?    | So the same code works on a teammate's machine with different paths/models without edits. |

---

## 7. Things to try next (great learning experiments)

1. **Change the embedding model.** Edit `.env`:
   `OLLAMA_EMBED_MODEL=mxbai-embed-large`. Then `ollama pull mxbai-embed-large`,
   delete `chroma_db/`, re-run `python ingest.py`. Compare retrieval quality.

2. **Change `TOP_K`.** Set it to 1 — answers may miss context. Set it to 8
   — you may flood the prompt with noise. There's a sweet spot.

3. **Print the prompt.** Add `print(prompt)` inside `pipeline.answer()`.
   Run a query, watch what's actually sent to the LLM. This is the single
   most enlightening exercise in RAG.

4. **Add your own docs.** Add new entries to `sample_docs.json` (your own
   notes, recipes, anything). Re-run ingest. Ask questions about them.

5. **Break it on purpose.** Ask the API a chemistry question whose answer
   is NOT in any doc (e.g. "Tell me about lithium batteries"). Watch
   retrieval pick weak matches and the LLM (hopefully) say "I don't know"
   thanks to the system instructions in `pipeline.SYSTEM_INSTRUCTIONS`.

6. **Tweak the system prompt.** Make it answer in JSON, or in the style
   of a pirate. You'll see how powerful prompt engineering is.

7. **Switch the LLM.** `OLLAMA_LLM_MODEL=deepseek-r1:8b`. Same code,
   different brain.

---

## 8. Mental checklist — "do I understand RAG now?"

You should be able to answer all of these without looking:

- What's the difference between an *embedding model* and a *chat model*?
- Why do we need a vector DB? Why not a normal SQL DB?
- What does "top-K=3" mean operationally?
- Where exactly in this codebase does *retrieval* happen?
- Where exactly does *generation* happen?
- What would happen if you ran `ingest.py` with one embedding model and
  then changed the model in `.env` without re-ingesting? *(Hint: the
  query vector and stored vectors live in different spaces; results
  would be garbage.)*
- Why is the `chroma_db/` folder in `.gitignore`?

If you can answer all 7, you've got the fundamentals. 🎯
