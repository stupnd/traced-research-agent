"""Chunk corpus PDFs into per-slide documents and embed into Chroma.

Run once (or re-run to rebuild the index):
    python ingest.py [--corpus ../corpus] [--db ../chroma_db]

Chunking strategy and embedding model TBD — see Step 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# TODO (Step 2): import chosen embedding model + Chroma client
# from langchain_openai import OpenAIEmbeddings   # option A
# from langchain_community.embeddings import ...  # option B (local)
# import chromadb


def load_pdf_pages(path: Path) -> list[dict]:
    """Return [{text, source, page_num}] for every page in a PDF."""
    import pypdf

    reader = pypdf.PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({
            "text": text.strip(),
            "source": f"{path.name} p.{i + 1}",
            "page_num": i + 1,
            "filename": path.name,
        })
    return pages


def chunk_page(page: dict, max_chars: int = 1500) -> list[dict]:
    """Split a slide's text into chunks.

    Default: one chunk per slide. If a slide exceeds max_chars,
    split at sentence boundaries (strategy confirmed in Step 2).
    """
    text = page["text"]
    if not text:
        return []
    if len(text) <= max_chars:
        return [page]

    # Naive sentence split for oversized slides
    sentences = text.replace("\n", " ").split(". ")
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) > max_chars and current:
            chunks.append({**page, "text": current.strip()})
            current = s + ". "
        else:
            current += s + ". "
    if current.strip():
        chunks.append({**page, "text": current.strip()})
    return chunks


def ingest(corpus_path: Path, db_path: Path) -> None:
    pdf_files = sorted(corpus_path.glob("*.pdf")) + sorted(corpus_path.glob("*.PDF"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {corpus_path}")
    print(f"Found {len(pdf_files)} PDFs in {corpus_path}")

    all_chunks: list[dict] = []
    for pdf in pdf_files:
        pages = load_pdf_pages(pdf)
        for page in pages:
            all_chunks.extend(chunk_page(page))
        print(f"  {pdf.name}: {len(pages)} pages → {sum(1 for c in all_chunks if c['filename'] == pdf.name)} chunks")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # TODO (Step 2): embed all_chunks and upsert into Chroma at db_path
    raise NotImplementedError("Embedding + Chroma upsert not yet implemented — see Step 2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="../corpus", type=Path)
    parser.add_argument("--db", default="../chroma_db", type=Path)
    args = parser.parse_args()
    ingest(args.corpus, args.db)
