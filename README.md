# AI Code Review & Architecture Assistant

Production-style backend for indexing source code repositories with local Ollama embeddings and FAISS.

## Phase 1 Implemented

- FastAPI application bootstrapped
- `POST /repositories/index` endpoint implemented
- Repository source support:
  - GitHub URL (clone/update)
  - Local path
- Loader rules:
  - Ignored directories: `node_modules`, `bin`, `obj`, `.git`, `venv`
  - Allowed extensions: `.py`, `.cs`, `.java`, `.js`, `.ts`, `.tsx`, `.jsx`
- Chunking and embedding pipeline
- FAISS vector persistence + metadata persistence
- Logging + error handling
- Explicit startup wiring via `app.state` (no dependency injection)

## Phase 2 Implemented

- `POST /chat` endpoint implemented with RAG flow
- Question embedding + FAISS similarity search
- Prompt construction from retrieved code chunks
- Ollama chat completion grounded by retrieved context
- Response includes `answer` and file `sources`

## Project Structure

```text
ai-code-assistant/
app/
 ├── main.py
 ├── api/
 │    ├── routes/
 │    │     ├── chat.py
 │    │     ├── repository.py
 ├── services/
 │    ├── github_service.py
 │    ├── embedding_service.py
 │    ├── vector_service.py
 │    ├── llm_service.py
 │    ├── rag_service.py
 ├── core/
 │    ├── config.py
 ├── models/
 │    ├── schemas.py
 ├── utils/
 │    ├── code_loader.py
 │    ├── chunker.py
```

## Setup

1. Create virtual environment (Python 3.12):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Configure environment:

```powershell
copy .env.example .env
```

4. Make sure Ollama is running locally at `http://localhost:11434`.

## Run

```powershell
uvicorn app.main:app --reload
```

## API

### `POST /repositories/index`

Request:

```json
{
  "repo_url": "https://github.com/user/repo"
}
```

or

```json
{
  "repo_url": "E:/path/to/local/repository"
}
```

Response:

```json
{
  "message": "Repository indexed successfully",
  "indexed_source": "...",
  "files_scanned": 30,
  "chunks_indexed": 140,
  "index_path": "data/indexes/code_index.faiss",
  "metadata_path": "data/indexes/code_metadata.json"
}
```

### `POST /chat`

Request:

```json
{
  "question": "Explain authentication flow"
}
```

Response:

```json
{
  "answer": "...",
  "sources": [
    {
      "file": "E:/repo/src/auth/service.ts",
      "explanation": "Retrieved as semantically relevant to the question."
    }
  ]
}
```

## Notes

- The app keeps a single active FAISS index in Phase 1/2.
