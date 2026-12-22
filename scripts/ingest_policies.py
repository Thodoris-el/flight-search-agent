"""Idempotent Markdown airline-policy ingestion CLI with SHA-256 skip logic."""

import argparse
from dataclasses import dataclass
from datetime import date
import hashlib
from pathlib import Path
import re
import sys
from typing import Callable, Sequence

from scripts.db import get_connection
from services.embeddings import get_embedding_model
from services.hnsw import validate_query_vector


DEFAULT_POLICIES_DIR = Path(__file__).resolve().parents[1] / "docs" / "policies"

POLICY_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS policy_documents (
    id BIGSERIAL PRIMARY KEY,
    airline_code VARCHAR(3) NOT NULL REFERENCES airlines(iata_code) ON DELETE CASCADE,
    source_path TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    effective_date DATE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS policy_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES policy_documents(id) ON DELETE CASCADE,
    airline_code VARCHAR(3) NOT NULL REFERENCES airlines(iata_code) ON DELETE CASCADE,
    section_heading TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    content TEXT NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    effective_date DATE,
    embedding VECTOR(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_policy_documents_airline_code
    ON policy_documents (airline_code);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_document_id
    ON policy_chunks (document_id);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_airline_code
    ON policy_chunks (airline_code);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding
    ON policy_chunks
    USING hnsw (embedding vector_cosine_ops);
"""

_TITLE_PATTERN = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_AIRLINE_CODE_PATTERN = re.compile(r"^Airline\s+Code:\s*([A-Za-z0-9]{2,3})\s*$", re.MULTILINE | re.IGNORECASE)
_EFFECTIVE_DATE_PATTERN = re.compile(r"^Effective\s+Date:\s*(\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE | re.IGNORECASE)
_HEADING_PATTERN = re.compile(r"^(#{2,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class ParsedPolicyChunk:
    airline_code: str
    section_heading: str
    chunk_index: int
    content: str
    content_hash: str
    effective_date: date | None


@dataclass(frozen=True)
class ParsedPolicyDocument:
    airline_code: str
    source_path: str
    title: str
    content_hash: str
    effective_date: date | None
    chunks: list[ParsedPolicyChunk]


def ensure_policy_schema(cursor) -> None:
    """Create policy tables and indexes idempotently without modifying flight data."""
    cursor.execute(POLICY_SCHEMA_SQL)


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_policy_metadata(markdown_text: str, source_path: str) -> dict:
    title_match = _TITLE_PATTERN.search(markdown_text)
    code_match = _AIRLINE_CODE_PATTERN.search(markdown_text)
    if not code_match:
        raise ValueError(f"Missing 'Airline Code:' metadata in {source_path}")
    date_match = _EFFECTIVE_DATE_PATTERN.search(markdown_text)
    effective_date = date.fromisoformat(date_match.group(1)) if date_match else None
    title = title_match.group(1).strip() if title_match else Path(source_path).stem
    return {
        "title": title,
        "airline_code": code_match.group(1).upper(),
        "effective_date": effective_date,
    }


def split_markdown_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split Markdown by ## and ### headings, preserving parent heading hierarchy."""
    sections: list[tuple[str, str]] = []
    current_h2: str | None = None
    current_heading: str | None = None
    buffer: list[str] = []

    def flush():
        if current_heading is None:
            return
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_heading, body))

    for line in markdown_text.splitlines():
        match = _HEADING_PATTERN.match(line)
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 2:
                current_h2 = heading
                current_heading = heading
            else:
                current_heading = f"{current_h2} > {heading}" if current_h2 else heading
            buffer = []
        elif current_heading is not None:
            buffer.append(line)

    flush()
    return sections


def chunk_text_words(
    text: str,
    *,
    max_words: int = 180,
    overlap_words: int = 30,
) -> list[str]:
    """Keep short sections intact; apply overlapping word window only above max_words."""
    if max_words < 1:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    step = max_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return chunks


def chunk_policy_document(
    markdown_text: str,
    source_path: str,
    *,
    max_words: int = 180,
    overlap_words: int = 30,
) -> ParsedPolicyDocument:
    metadata = parse_policy_metadata(markdown_text, source_path)
    doc_hash = compute_sha256(markdown_text)
    sections = split_markdown_sections(markdown_text)
    if not sections:
        raise ValueError(f"No ##/### sections found in {source_path}")

    chunks: list[ParsedPolicyChunk] = []
    chunk_index = 0
    for heading, body in sections:
        for piece in chunk_text_words(body, max_words=max_words, overlap_words=overlap_words):
            chunk_hash = compute_sha256(f"{metadata['airline_code']}|{heading}|{piece}")
            chunks.append(
                ParsedPolicyChunk(
                    airline_code=metadata["airline_code"],
                    section_heading=heading,
                    chunk_index=chunk_index,
                    content=piece,
                    content_hash=chunk_hash,
                    effective_date=metadata["effective_date"],
                )
            )
            chunk_index += 1

    return ParsedPolicyDocument(
        airline_code=metadata["airline_code"],
        source_path=source_path,
        title=metadata["title"],
        content_hash=doc_hash,
        effective_date=metadata["effective_date"],
        chunks=chunks,
    )


def load_policy_documents(
    policies_dir: Path,
    *,
    max_words: int = 180,
    overlap_words: int = 30,
) -> list[ParsedPolicyDocument]:
    project_root = Path(__file__).resolve().parents[1]
    documents = []
    for path in sorted(Path(policies_dir).glob("*.md")):
        try:
            rel_path = path.resolve().relative_to(project_root).as_posix()
        except ValueError:
            rel_path = path.as_posix()
        text = path.read_text(encoding="utf-8")
        documents.append(
            chunk_policy_document(text, rel_path, max_words=max_words, overlap_words=overlap_words)
        )
    return documents


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = get_embedding_model().encode(list(texts), normalize_embeddings=True)
    return [[float(value) for value in vector] for vector in vectors]


def ingest_policy_files(
    connection,
    documents: Sequence[ParsedPolicyDocument],
    *,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    force: bool = False,
    prune: bool = False,
) -> dict[str, int]:
    """Ingest parsed policy documents idempotently with SHA-256 skip logic and optional pruning."""
    embed = embed_fn or embed_texts
    stats = {"ingested": 0, "skipped": 0, "chunks_written": 0, "deleted": 0}

    with connection.transaction():
        with connection.cursor() as cursor:
            ensure_policy_schema(cursor)

    for doc in documents:
        with connection.transaction():
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT id, content_hash FROM policy_documents WHERE source_path = %s",
                    (doc.source_path,),
                )
                existing = cursor.fetchone()
                if existing is not None and not force:
                    doc_id, existing_hash = existing
                    cursor.execute(
                        "SELECT count(*), count(*) FILTER (WHERE embedding IS NULL) "
                        "FROM policy_chunks WHERE document_id = %s",
                        (doc_id,),
                    )
                    chunk_count, null_embeddings = cursor.fetchone()
                    if existing_hash == doc.content_hash and chunk_count == len(doc.chunks) and null_embeddings == 0:
                        stats["skipped"] += 1
                        continue

                embedding_inputs = [
                    f"Airline: {doc.title} ({chunk.airline_code}). Section: {chunk.section_heading}. {chunk.content}"
                    for chunk in doc.chunks
                ]
                vectors = list(embed(embedding_inputs))
                if len(vectors) != len(doc.chunks):
                    raise RuntimeError(
                        f"Embedding count mismatch for {doc.source_path}: expected {len(doc.chunks)}, got {len(vectors)}"
                    )

                cursor.execute(
                    """
                    INSERT INTO policy_documents (airline_code, source_path, title, content_hash, effective_date, updated_at)
                    VALUES (%s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (source_path) DO UPDATE SET
                        airline_code = EXCLUDED.airline_code,
                        title = EXCLUDED.title,
                        content_hash = EXCLUDED.content_hash,
                        effective_date = EXCLUDED.effective_date,
                        updated_at = NOW()
                    RETURNING id
                    """,
                    (doc.airline_code, doc.source_path, doc.title, doc.content_hash, doc.effective_date),
                )
                doc_id = cursor.fetchone()[0]

                cursor.execute("DELETE FROM policy_chunks WHERE document_id = %s", (doc_id,))
                for chunk, vector in zip(doc.chunks, vectors):
                    vector_literal = validate_query_vector(vector)
                    cursor.execute(
                        """
                        INSERT INTO policy_chunks (
                            document_id, airline_code, section_heading, chunk_index,
                            content, content_hash, effective_date, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                        """,
                        (
                            doc_id,
                            chunk.airline_code,
                            chunk.section_heading,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.content_hash,
                            chunk.effective_date,
                            vector_literal,
                        ),
                    )
                stats["ingested"] += 1
                stats["chunks_written"] += len(doc.chunks)

    if prune:
        active_paths = [doc.source_path for doc in documents]
        with connection.transaction():
            with connection.cursor() as cursor:
                if active_paths:
                    cursor.execute(
                        "DELETE FROM policy_documents WHERE NOT (source_path = ANY(%s))",
                        (active_paths,),
                    )
                else:
                    cursor.execute("DELETE FROM policy_documents")
                stats["deleted"] = max(0, cursor.rowcount)

    return stats


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Ingest airline policy Markdown files into PostgreSQL/pgvector")
    parser.add_argument("--policies-dir", default=str(DEFAULT_POLICIES_DIR))
    parser.add_argument("--max-words", type=int, default=180)
    parser.add_argument("--overlap-words", type=int, default=30)
    parser.add_argument("--force", action="store_true", help="Re-embed and rewrite unchanged documents")
    args = parser.parse_args(argv)

    documents = load_policy_documents(
        Path(args.policies_dir),
        max_words=args.max_words,
        overlap_words=args.overlap_words,
    )
    if not documents:
        print(f"No policy Markdown files found in {args.policies_dir}")
        return 0

    with get_connection() as connection:
        stats = ingest_policy_files(connection, documents, force=args.force, prune=True)

    print(
        f"Policy ingestion complete: {stats['ingested']} ingested, "
        f"{stats['skipped']} skipped, {stats['chunks_written']} chunks written, "
        f"{stats['deleted']} deleted."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
