"""SHA-256 keyed Docling / PDF parse cache backed by local SQLite.

Prevents redundant PDF parsing across downstream multi-agent stages
(Template Extraction, INSPECT-SR, RoB 2, ROBINS-I, JBI/NOS).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .pdf_reader import PDFReader
from .semantic_chunker import SemanticDocumentChunker


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_pdf_sha256(pdf_path: str | Path) -> str:
    """Return the hex SHA-256 digest of ``pdf_path``."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def render_imrad_chunk(chunk_val: Any) -> str:
    """Normalize an IMRaD bucket value (``str``, ``dict``, or ``list[dict]``) into readable text."""
    if not chunk_val:
        return ""
    if isinstance(chunk_val, str):
        return chunk_val.strip()
    if isinstance(chunk_val, dict):
        page = chunk_val.get("page")
        body = str(chunk_val.get("text") or chunk_val.get("markdown") or "").strip()
        if not body:
            body = json.dumps(chunk_val, ensure_ascii=False)
        return f"[Page {page}] {body}".strip() if page is not None else body
    if isinstance(chunk_val, list):
        parts = [render_imrad_chunk(item) for item in chunk_val]
        return "\n".join(p for p in parts if p)
    return str(chunk_val).strip()


@dataclass
class CachedPDFParse:
    """Normalized cached parse payload for a single PDF document."""

    pdf_hash: str
    source_path: str
    page_texts: dict[int, str] = field(default_factory=dict)
    tables_data: list[dict[str, Any]] = field(default_factory=list)
    imrad_chunks: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    markdown: str = ""
    parser_backend: str = "docling"
    created_at: str = field(default_factory=_utc_now)
    cache_hit: bool = False

    def full_text(self) -> str:
        """Return concatenated page texts with page markers if non-empty, else markdown."""
        if self.page_texts:
            parts = []
            for pnum in sorted(self.page_texts):
                parts.append(f"--- Page {pnum} ---\n{self.page_texts[pnum]}")
            return "\n\n".join(parts)
        if self.markdown:
            return self.markdown
        rendered = [render_imrad_chunk(v) for v in self.imrad_chunks.values()]
        return "\n\n".join(p for p in rendered if p)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pdf_hash": self.pdf_hash,
            "source_path": self.source_path,
            "page_texts": {str(k): v for k, v in sorted(self.page_texts.items())},
            "tables_data": self.tables_data,
            "imrad_chunks": self.imrad_chunks,
            "metadata": self.metadata,
            "markdown": self.markdown,
            "parser_backend": self.parser_backend,
            "created_at": self.created_at,
            "cache_hit": self.cache_hit,
        }


def resolve_cache_db_path(project_dir: Path | str | None = None) -> Path:
    """Resolve the default SQLite path for the SHA-256 PDF parse cache."""
    if project_dir is not None:
        return Path(project_dir) / "cache" / "docling_cache.db"
    return Path.cwd() / ".cache" / "docling_cache.db"


class DoclingParseCache:
    """Persistent SHA-256 keyed SQLite cache of parsed PDF IMRaD chunks & page texts."""

    def __init__(self, cache_db_path: Path | str) -> None:
        self.db_path = Path(cache_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pdf_parse_cache (
                    pdf_hash TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL DEFAULT 0,
                    page_texts_json TEXT NOT NULL,
                    tables_json TEXT NOT NULL,
                    imrad_chunks_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    markdown TEXT NOT NULL DEFAULT '',
                    parser_backend TEXT NOT NULL DEFAULT 'docling',
                    created_at TEXT NOT NULL
                )
                """
            )

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pdf_parse_cache").fetchone()
            return int(row["cnt"]) if row else 0

    def get(self, pdf_hash: str) -> Optional[CachedPDFParse]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pdf_parse_cache WHERE pdf_hash = ?",
                (pdf_hash,),
            ).fetchone()
        if row is None:
            return None

        raw_pages = json.loads(row["page_texts_json"] or "{}")
        page_texts = {int(k): str(v) for k, v in raw_pages.items()}
        return CachedPDFParse(
            pdf_hash=str(row["pdf_hash"]),
            source_path=str(row["source_path"]),
            page_texts=page_texts,
            tables_data=json.loads(row["tables_json"] or "[]"),
            imrad_chunks=json.loads(row["imrad_chunks_json"] or "{}"),
            metadata=json.loads(row["metadata_json"] or "{}"),
            markdown=str(row["markdown"] or ""),
            parser_backend=str(row["parser_backend"] or "docling"),
            created_at=str(row["created_at"]),
            cache_hit=True,
        )

    def get_for_pdf(self, pdf_path: Path | str) -> Optional[CachedPDFParse]:
        return self.get(compute_pdf_sha256(pdf_path))

    def put(self, parsed: CachedPDFParse, *, file_size: int = 0) -> CachedPDFParse:
        pages_payload = json.dumps(
            {str(k): v for k, v in sorted(parsed.page_texts.items())},
            ensure_ascii=False,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pdf_parse_cache (
                    pdf_hash, source_path, file_size,
                    page_texts_json, tables_json, imrad_chunks_json,
                    metadata_json, markdown, parser_backend, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pdf_hash) DO UPDATE SET
                    source_path = excluded.source_path,
                    file_size = excluded.file_size,
                    page_texts_json = excluded.page_texts_json,
                    tables_json = excluded.tables_json,
                    imrad_chunks_json = excluded.imrad_chunks_json,
                    metadata_json = excluded.metadata_json,
                    markdown = excluded.markdown,
                    parser_backend = excluded.parser_backend,
                    created_at = excluded.created_at
                """,
                (
                    parsed.pdf_hash,
                    parsed.source_path,
                    int(file_size),
                    pages_payload,
                    json.dumps(parsed.tables_data, ensure_ascii=False),
                    json.dumps(parsed.imrad_chunks, ensure_ascii=False),
                    json.dumps(parsed.metadata, ensure_ascii=False),
                    parsed.markdown,
                    parsed.parser_backend,
                    parsed.created_at,
                ),
            )
        return parsed

    def invalidate(self, pdf_hash: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM pdf_parse_cache WHERE pdf_hash = ?",
                (pdf_hash,),
            )
            return cur.rowcount > 0

    def _parse_uncached(
        self,
        path: Path,
        *,
        pdf_hash: str,
        output_dir: Path | str | None = None,
        parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    ) -> CachedPDFParse:
        chunker = SemanticDocumentChunker()

        if parser_fn is not None:
            payload = dict(parser_fn(path) or {})
            raw_pages = payload.get("page_texts") or {}
            page_texts = {int(k): str(v) for k, v in raw_pages.items()}
            tables_data = list(payload.get("tables_data") or [])
            imrad_chunks = payload.get("imrad_chunks")
            if not imrad_chunks:
                imrad_chunks = chunker.chunk_text_fallback(page_texts, tables_data=tables_data)
            markdown = str(payload.get("markdown") or "")
            if not markdown and page_texts:
                markdown = "\n\n".join(
                    f"--- Page {p} ---\n{txt}" for p, txt in sorted(page_texts.items())
                )
            return CachedPDFParse(
                pdf_hash=pdf_hash,
                source_path=str(path.resolve()),
                page_texts=page_texts,
                tables_data=tables_data,
                imrad_chunks=dict(imrad_chunks),
                metadata=dict(payload.get("metadata") or {"pdf_path": str(path)}),
                markdown=markdown,
                parser_backend=str(payload.get("parser_backend") or "custom"),
                created_at=_utc_now(),
                cache_hit=False,
            )

        # Primary path: full Docling extraction via ExtractionEngine only when docling is installed
        if importlib.util.find_spec("docling") is not None:
            try:
                from .extraction_engine import ExtractionEngine

                out_dir = Path(output_dir) if output_dir is not None else self.db_path.parent / "docling_runs"
                with contextlib.redirect_stdout(io.StringIO()):
                    engine = ExtractionEngine(path, output_dir=out_dir)
                    result = engine.process_pdf_full()
                bundle = result["bundle"]
                page_texts = {int(k): str(v) for k, v in (bundle.page_texts or {}).items()}
                tables_data = list(bundle.tables_data or [])
                has_content = any(v.strip() for v in page_texts.values()) or bool((bundle.markdown or "").strip())
                if has_content:
                    if getattr(bundle, "docling_doc", None) is not None:
                        imrad_chunks = chunker.chunk_bundle(bundle)
                    else:
                        imrad_chunks = chunker.chunk_text_fallback(page_texts, tables_data=tables_data)
                    return CachedPDFParse(
                        pdf_hash=pdf_hash,
                        source_path=str(path.resolve()),
                        page_texts=page_texts,
                        tables_data=tables_data,
                        imrad_chunks=imrad_chunks,
                        metadata=dict(result.get("metadata") or {}),
                        markdown=str(bundle.markdown or ""),
                        parser_backend="docling",
                        created_at=_utc_now(),
                        cache_hit=False,
                    )
            except Exception:
                pass

        # Fallback path: lightweight pypdf/pdfplumber page extraction + IMRaD heuristic chunking
        reader = PDFReader(path)
        page_texts = reader.read_pages_dict()
        imrad_chunks = chunker.chunk_text_fallback(page_texts, tables_data=[])
        markdown = "\n\n".join(
            f"--- Page {p} ---\n{txt}" for p, txt in sorted(page_texts.items())
        )
        return CachedPDFParse(
            pdf_hash=pdf_hash,
            source_path=str(path.resolve()),
            page_texts=page_texts,
            tables_data=[],
            imrad_chunks=imrad_chunks,
            metadata={"study_id": path.stem, "page_count": len(page_texts)},
            markdown=markdown,
            parser_backend="pypdf_fallback",
            created_at=_utc_now(),
            cache_hit=False,
        )

    def get_or_parse(
        self,
        pdf_path: Path | str,
        *,
        force_reparse: bool = False,
        output_dir: Path | str | None = None,
        parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    ) -> CachedPDFParse:
        """Return cached parse by PDF SHA-256 hash, parsing only on cache miss."""
        path = Path(pdf_path)
        pdf_hash = compute_pdf_sha256(path)
        if not force_reparse:
            existing = self.get(pdf_hash)
            if existing is not None:
                return existing

        parsed = self._parse_uncached(
            path,
            pdf_hash=pdf_hash,
            output_dir=output_dir,
            parser_fn=parser_fn,
        )
        file_size = path.stat().st_size if path.is_file() else 0
        self.put(parsed, file_size=file_size)
        return parsed
