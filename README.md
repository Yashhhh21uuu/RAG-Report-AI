# RAG Report Studio (Local, Free, Open‑Source‑Friendly)

This is a minimal end‑to‑end app that lets you:

1. Upload a document (`.pdf`, `.docx`, `.txt`, `.md`, `.xlsx`)
2. Run a **RAG‑style pipeline** (chunk ➜ embed ➜ retrieve ➜ generate)
3. Get a **one‑page AI‑analyzed report** in your browser

All using **open‑source models** and **no paid API keys**.

---

## 1. Requirements

- Python 3.10+ (works well on Linux/macOS; Windows should also work)
- ~8–10 GB free disk space (for Python env + models)
- Internet **only once** to download the models the first time:
  - `sentence-transformers/all-MiniLM-L6-v2`
  - `google/flan-t5-base` (or any other local text‑generation model you prefer)

After models are cached locally by `transformers` / `sentence-transformers`, you can run fully offline.

---

## 2. Quick start

### Backend

```bash
cd backend
./run.sh
```

What this script does:

1. Creates a local virtualenv `.venv` (if not present)
2. Installs dependencies from `requirements.txt`
3. Starts a FastAPI server on **http://0.0.0.0:8000**

You can also run it manually:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend

Just open `frontend/index.html` in your browser (e.g. double‑click it, or use a simple static server).

The UI will call `http://localhost:8000/analyze`.

---

## 3. How the RAG pipeline works

Implementation is in `backend/app/rag.py`:

1. **Extract text** from the uploaded file
   - `.pdf` → `pypdf`
   - `.docx` → `python-docx`
   - `.xlsx` → `openpyxl` (joins cell values row‑by‑row)
   - `.txt`, `.md` → direct UTF‑8 decode

2. **Chunking**
   - Very simple character‑based chunking (~800 chars, 150‑char overlap)
   - Keeps implementation light and language‑agnostic

3. **Embeddings + Vector Index**
   - Embeddings via `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`
   - Vector index in memory using **FAISS** (L2)

4. **Retrieval**
   - For this app we use a generic query:
     > "Summarize this document and highlight the most important insights and actions."
   - Retrieve top‑k (default 8) most relevant chunks

5. **Generation (Report)**
   - Use a local text‑generation model via `transformers` pipeline:
     - Default: `google/flan-t5-base`
   - Prompt instructs the model to write a **single, clear one‑page report** (approx. 400–600 words) with:
     - Overview
     - Key points
     - Risks / limitations
     - Actionable next steps

You can tweak:
- Chunk size / overlap
- `top_k` retrieved chunks
- Generation model & parameters

---

## 4. Switching to a different free model

By default:

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Generator: `google/flan-t5-base`

You can change them **without editing code** using environment variables:

```bash
export EMBED_MODEL="sentence-transformers/all-MiniLM-L12-v2"
export GEN_MODEL="google/flan-t5-large"  # or any text2text model on Hugging Face
# Optional: choose device
export TORCH_DEVICE="cuda:0"  # or leave unset for CPU
./run.sh
```

Make sure the model you choose is:

- License‑compatible for your use
- Small enough for your hardware

---

## 5. Notes & limitations

- This is a **minimal demo**, not a production‑ready system.
- For large documents, you may want:
  - More advanced chunking (sentence / paragraph aware)
  - Persistent vector store (e.g. Chroma / Qdrant) instead of in‑memory FAISS
  - Better prompt engineering / custom report templates per domain
- The "one page" length is approximate and controlled via:
  - Prompt wording
  - `max_new_tokens` in `generate_report` (currently 512)

---

## 6. Project structure

```text
rag_report_app/
  backend/
    app/
      __init__.py
      main.py      # FastAPI app, /health and /analyze endpoints
      rag.py       # Text extraction + RAG pipeline
    requirements.txt
    run.sh         # Helper script to create venv, install deps, start server
  frontend/
    index.html     # Simple UI: upload file, call API, show report
```

---

## 7. Using it in your own project

- You can copy `backend/app/rag.py` into your project and import `SimpleRAG`.
- Call `SimpleRAG().run_pipeline(filename, file_bytes)` wherever you handle uploads.
- Or, connect to the FastAPI `/analyze` endpoint from your existing frontend or backend.

---

Happy hacking! 🚀
