# terminal-rag

A minimal terminal-based RAG (Retrieval-Augmented Generation) app in Python. Ask questions about any PDF from the command line — no frameworks, no LangChain.

## Architecture

```
PDF File
   │
   ▼
[PyMuPDF]  ──── Text Extraction ────▶  Raw Text
                                           │
                                           ▼
                                     [Chunking]
                                    (500 chars, 50 overlap)
                                           │
                                           ▼
                                  [sentence-transformers]
                                  (all-MiniLM-L6-v2)
                                           │
                                           ▼
                                    [FAISS Index]
                                    (flat L2 index)
                                           │
                         User Query ──────▶│
                                           ▼
                                  [Vector Similarity]
                                    (top-k chunks)
                                           │
                                           ▼
                                    [Claude API]
                              (claude-haiku-4-5-20251001)
                                           │
                                           ▼
                                        Answer
```

## Stack

| Component | Library |
|-----------|---------|
| PDF parsing | PyMuPDF (`fitz`) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Vector search | `faiss-cpu` |
| LLM | `anthropic` SDK — `claude-haiku-4-5-20251001` |

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install anthropic pymupdf sentence-transformers faiss-cpu numpy
export ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

```bash
python rag.py --pdf <path/to/file.pdf> --query "<your question>"
```

Optional flag:

| Flag | Default | Description |
|------|---------|-------------|
| `--top-k` | `5` | Number of chunks to retrieve |

### Example

```bash
python rag.py --pdf sample.pdf --query "what is this document about?" --top-k 3
```

## How it works

1. **Extract** — PyMuPDF reads every page of the PDF into a single text string.
2. **Chunk** — The text is split into overlapping 500-character windows (50-char overlap) so context isn't lost at boundaries.
3. **Embed** — Each chunk is encoded into a 384-dimensional vector using `all-MiniLM-L6-v2`.
4. **Index** — Vectors are stored in a FAISS flat L2 index (exact nearest-neighbour search, in memory).
5. **Retrieve** — The user query is embedded and the top-k closest chunks are returned by FAISS.
6. **Generate** — The retrieved chunks and query are sent to Claude, which streams an answer grounded in the retrieved context.
