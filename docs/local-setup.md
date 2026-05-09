# Running rag-runes on macOS — from scratch

## System requirements

- macOS 12 or later
- ~8 GB RAM
- ~15 GB free disk (Ollama models + Python env + index data)

---

## Step 1 — Install Homebrew

Homebrew is the standard macOS package manager. Skip if you already have it (`brew --version`).

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

After it finishes, follow any printed instructions to add `brew` to your PATH (Apple Silicon Macs show an extra step).

---

## Step 2 — Install Python

macOS ships with an old Python. Install a current one:

```bash
brew install python@3.12
```

Verify:

```bash
python3 --version   # should say 3.12.x
```

---

## Step 3 — Install Ollama

Download and install from https://ollama.com — there is a `.dmg` installer for macOS.

After installation, Ollama runs as a menu bar app. You can also start it from Terminal:

```bash
ollama serve
```

Pull the required models (this downloads ~6 GB total):

```bash
ollama pull glm-ocr:q8_0
ollama pull minimax-m2.5:cloud
```

---

## Step 4 — Get the code

```bash
git clone <your-repo-url>
cd rag-runes
```

---

## Step 5 — Create a virtual environment

A virtual environment keeps this project's packages isolated from the rest of your system.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt will now start with `(.venv)`. You must run this `source` command every time you open a new terminal for this project.

---

## Step 6 — Install dependencies

```bash
# Verify you have Python 3.10 or newer
python3 --version   # must be 3.10+

# If this shows an older Python, install a newer one (see Step 2)
# or use the Homebrew-provided python executable directly:
# /opt/homebrew/opt/python@3.12/bin/python3 --version

# Create and activate a virtual environment using the python you will use
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[ml]"
```

This installs FastAPI, PyMuPDF, SentenceTransformers, PyTorch, and all other runtime dependencies. First run takes a few minutes.

---

## Step 7 — Configure

```bash
cp config/settings.example.toml config/settings.toml
cp .env.example .env
```

The defaults work out of the box for local Ollama — no edits needed unless you are using remote/cloud API keys.

If you have API keys for a cloud LLM endpoint, add them to `.env`:

```dotenv
RAG_SEGMENTER_API_KEY=your-key-here
RAG_ANSWER_API_KEY=your-key-here
```

---

## Step 8 — Create data directories

```bash
mkdir -p books data/index
```

---

## Step 9 — Start the server

Make sure Ollama is running (check the menu bar icon or run `ollama serve`), then:

```bash
python server.py
```

The server starts at `http://localhost:8000`. Check it is healthy:

```bash
curl http://localhost:8000/health
```

A healthy response: `{"status": "ok", ...}`. If something is wrong, the response includes an `"errors"` list with the exact cause.

---

## Step 10 — Ingest a PDF

```bash
curl -X POST \
  -F "file=@/path/to/your/book.pdf" \
  http://localhost:8000/books/upload-ingest
```

Ingestion runs OCR on images, segments text, builds the document tree, and saves the index to `data/index/`. Expect a few minutes per book.

---

## Step 11 — Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Что такое орхонские руны?",
    "top_k": 8,
    "branch_factor": 4,
    "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2"
  }'
```

Response fields:
- `answer` — LLM answer with page citations
- `reading_pages` — pages recommended for further reading
- `context_hits` — raw retrieved chunks/images

---

## Reopening the project later

Every new terminal session:

```bash
cd rag-runes
source .venv/bin/activate   # re-activate the virtual environment
python server.py
```

---

## Configuration reference

All `config/settings.toml` values can be overridden via `.env`:

| Env var | What it controls | Default |
|---------|-----------------|---------|
| `RAG_HOST` | server host | `0.0.0.0` |
| `RAG_PORT` | server port | `8000` |
| `RAG_BOOKS_DIR` | where PDFs are stored | `books` |
| `RAG_INDEX_DIR` | where the index is saved | `data/index` |
| `GLM_OCR_ENDPOINT` | OCR model endpoint | `http://127.0.0.1:11434/v1/chat/completions` |
| `RAG_SEGMENTER_ENDPOINT` | segmenter LLM endpoint | same |
| `RAG_ANSWER_ENDPOINT` | answer LLM endpoint | same |
| `RAG_EMBEDDER` | HuggingFace embedding model | `paraphrase-multilingual-MiniLM-L12-v2` |
| `RAG_BOOTSTRAP_ON_STARTUP` | rebuild index on server start | `false` |

---

## Troubleshooting

**`python3 -m venv .venv` fails** — run `brew install python@3.12` and try again.

**`source .venv/bin/activate` says "No such file"** — you are not inside the `rag-runes` directory. Run `cd rag-runes` first.

**Note about pip flags** — do not pass obsolete pip flags (for example `--use-feature=2020-resolver`) when running `pip install` — modern pip releases do not accept that option and will error.

**Health check shows embedder/reranker errors on first start** — SentenceTransformer models download automatically from HuggingFace on first startup. This is normal; wait for the download to finish.

**Ollama connection refused** — Ollama is not running. Click the menu bar icon to start it, or run `ollama serve` in a separate terminal.

**Apple Silicon (M1/M2/M3/M4) PyTorch warning** — PyTorch works on Apple Silicon via CPU. For GPU acceleration add `device_map="mps"` in model loading, but it is not required.
