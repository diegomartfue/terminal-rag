"""
Terminal-based RAG (Retrieval-Augmented Generation) application.

Architecture:
  1. PDF Parsing    - Extract raw text from a PDF using PyMuPDF (fitz)
  2. Chunking       - Split text into overlapping fixed-size chunks
  3. Embedding      - Encode each chunk with sentence-transformers (all-MiniLM-L6-v2)
  4. Indexing       - Store embeddings in a FAISS flat-L2 index (in memory)
  5. Retrieval      - Embed the user query, find the top-k nearest chunks via FAISS
  6. Generation     - Send retrieved context + query to Claude (claude-haiku-4-5-20251001)
                      and stream the answer to stdout
"""

import argparse
import os
import sys
import textwrap

import anthropic
import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Constants ──────────────────────────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 50      # overlap between consecutive chunks
MAX_TOKENS = 1024       # max tokens for Claude's response


# ── Step 1: PDF text extraction ────────────────────────────────────────────────
def extract_text(pdf_path: str) -> str:
    """Extract all text from a PDF file, page by page."""
    doc = fitz.open(pdf_path)
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    return "\n".join(pages)


# ── Step 2: Chunking ───────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping fixed-size character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


# ── Step 3 & 4: Embed + index ──────────────────────────────────────────────────
def build_index(chunks: list[str], model: SentenceTransformer):
    """Embed all chunks and store them in a FAISS flat-L2 index."""
    print(f"Embedding {len(chunks)} chunks with '{EMBED_MODEL}'...")
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings


# ── Step 5: Retrieval ──────────────────────────────────────────────────────────
def retrieve(query: str, model: SentenceTransformer, index, chunks: list[str], top_k: int):
    """Embed the query and return the top-k most relevant chunks."""
    q_vec = model.encode([query], convert_to_numpy=True).astype(np.float32)
    distances, indices = index.search(q_vec, top_k)
    results = []
    rank = 0
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:   # FAISS returns -1 when fewer vectors exist than top_k
            continue
        rank += 1
        results.append((rank, idx, dist, chunks[idx]))
    return results


# ── Step 6: Generation ─────────────────────────────────────────────────────────
def generate(query: str, retrieved_chunks: list[tuple], client: anthropic.Anthropic) -> None:
    """Send query + context to Claude and stream the response to stdout."""
    context_parts = []
    for rank, idx, dist, text in retrieved_chunks:
        context_parts.append(f"[Chunk {idx} | rank {rank}]\n{text}")
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY the "
        "provided context excerpts. If the answer isn't in the context, say so clearly."
    )

    user_message = f"Context:\n{context}\n\nQuestion: {query}"

    print("\n" + "=" * 70)
    print("Claude's answer:")
    print("=" * 70)

    with client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n" + "=" * 70)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Terminal RAG: ask questions about a PDF using Claude."
    )
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve (default: 5)")
    args = parser.parse_args()

    # Validate inputs
    if not os.path.isfile(args.pdf):
        print(f"Error: PDF not found: {args.pdf}", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    # ── Pipeline ──
    print(f"\n[1/4] Extracting text from '{args.pdf}'...")
    text = extract_text(args.pdf)
    if not text.strip():
        print("Error: No text could be extracted from the PDF.", file=sys.stderr)
        sys.exit(1)
    print(f"      Extracted {len(text):,} characters.")

    print(f"\n[2/4] Chunking text (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    chunks = chunk_text(text)
    print(f"      Created {len(chunks)} chunks.")

    print(f"\n[3/4] Loading embedding model and building FAISS index...")
    embed_model = SentenceTransformer(EMBED_MODEL)
    index, _ = build_index(chunks, embed_model)
    print(f"      Index built with {index.ntotal} vectors (dim={index.d}).")

    print(f"\n[4/4] Retrieving top-{args.top_k} chunks for query: \"{args.query}\"")
    results = retrieve(args.query, embed_model, index, chunks, args.top_k)

    print("\n" + "-" * 70)
    print("Retrieved chunks:")
    print("-" * 70)
    for rank, idx, dist, text_chunk in results:
        preview = textwrap.shorten(text_chunk, width=120, placeholder="…")
        print(f"  Rank {rank} | Chunk #{idx:>4} | L2 dist={dist:.4f}")
        print(f"  {preview}\n")

    # Generate answer
    anthropic_client = anthropic.Anthropic(api_key=api_key)
    generate(args.query, results, anthropic_client)


if __name__ == "__main__":
    main()
