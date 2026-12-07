"""Copyright-Compliant Local SGK & Hybrid RAG Builder (`build_sgk_rag.py`).

Open-Source Hygiene Rule:
  - This repository NEVER stores or commits copyrighted NXBGDVN PDFs or verbatim textbook text.
  - Researchers download the official free digital textbooks ("Kết nối tri thức với cuộc sống",
    updated per Thông tư 17/2025/TT-BGDĐT) directly from `https://taphuan.nxbgd.vn` into a
    git-ignored local directory (`data/sgk_pdfs/`) and run this script to build a local
    SQLite FTS5 / Hybrid Grounded-QA RAG store (`data/sgk_rag/sgk_kntt_2025.sqlite3`).

Usage:
  # 1. Generate clean metadata manifest template (zero copyrighted text)
  python -m data_factory.build_sgk_rag init-manifest --out ./data/sgk_manifest.json

  # 2. Index locally downloaded PDF/TXT/MD files into SQLite FTS5
  python -m data_factory.build_sgk_rag index --input-dir ./data/sgk_pdfs --db-path ./data/sgk_rag/sgk_kntt_2025.sqlite3

  # 3. Query grounded passages with exact citations
  python -m data_factory.build_sgk_rag query --db-path ./data/sgk_rag/sgk_kntt_2025.sqlite3 --q "Hoàng Sa Trường Sa" --subject dia_ly
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np

from architecture.prompt_format import sanitize_untrusted_text, wrap_untrusted_rag_context

OFFICIAL_PORTAL_URL = "https://taphuan.nxbgd.vn"
OFFICIAL_CANH_DIEU_URL = "https://www.hoc10.vn/tu-sach/"
OFFICIAL_SERIES = "Kết nối tri thức với cuộc sống"
OFFICIAL_CANH_DIEU_SERIES = "Cánh Diều (VEPIC)"
OFFICIAL_CIRCULAR = "Thông tư 17/2025/TT-BGDĐT"

DEFAULT_AZURE_EMBED_MODEL = "Cohere-Embed-V5-Pro"
DEFAULT_AZURE_RERANK_MODEL = "Cohere-rerank-v5-pro"
DEFAULT_OPENROUTER_EMBED_MODEL = "qwen/qwen3-embedding-8b"
DEFAULT_OPENROUTER_RERANK_MODEL = "cohere/rerank-5-pro"
DEFAULT_ENV_VAULT_PATH = Path("/Users/starrybooapp/Desktop/AISoloFounder/.env.vault")

EmbedFn = Callable[[list[str], str], list[list[float]]]
RerankFn = Callable[[str, list[str], int], list[tuple[int, float]]]


def _read_dotenv_in_memory(path: Path) -> dict[str, str]:
    """Read key=value pairs from a `.env` file strictly in memory without mutating os.environ."""
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def _resolve_secret(key_name: str, extra_paths: list[Path] | None = None) -> str:
    """Resolve an API credential from os.environ or local `.env` files strictly in-memory."""
    if val := os.environ.get(key_name, "").strip():
        return val
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [repo_root / ".env", DEFAULT_ENV_VAULT_PATH]
    if extra_paths:
        candidates = extra_paths + candidates
    for p in candidates:
        kv = _read_dotenv_in_memory(p)
        if val := kv.get(key_name, "").strip():
            return val
    return ""


def _extract_url_root(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return url.rstrip("/")


@dataclass
class SGKCatalogEntry:
    """Metadata schema for an official NXBGDVN textbook or administrative decree."""

    doc_id: str
    title: str
    subject: str  # e.g., lich_su, dia_ly, gdcd, ktpl, toan, vat_ly, hoa_hoc, sinh_hoc
    grade: int  # 1..12 (or 0 for official administrative decree)
    series: str = OFFICIAL_SERIES
    circular_ref: str = OFFICIAL_CIRCULAR
    source_url: str = OFFICIAL_PORTAL_URL
    local_filename: str = ""
    edition_year: int = 2025
    copyright_notice: str = (
        "Copyright belongs to NXBGDVN / competent state authority. "
        "Local research copy only; DO NOT commit raw files to Git."
    )


@dataclass
class SGKChunk:
    """Single grounded passage stored in the local SQLite FTS5 / Hybrid RAG index."""

    chunk_id: str
    doc_id: str
    subject: str
    grade: int
    title: str
    chapter: str
    page_num: int
    circular_ref: str
    source_url: str
    content: str
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.sha256:
            self.sha256 = hashlib.sha256(self.content.encode("utf-8")).hexdigest()[:16]

    def citation_label(self) -> str:
        return f"[{self.title} ({self.circular_ref}), {self.chapter}, tr. {self.page_num}]"


@dataclass
class SGKManifest:
    schema_version: str = "1.0"
    portal_url: str = OFFICIAL_PORTAL_URL
    circular_ref: str = OFFICIAL_CIRCULAR
    entries: list[SGKCatalogEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "portal_url": self.portal_url,
            "circular_ref": self.circular_ref,
            "entries": [asdict(e) for e in self.entries],
        }


def default_kntt_2025_manifest() -> SGKManifest:
    """Return metadata-only manifest template for GDPT 2018 Social Sciences & Admin updates."""
    entries = [
        SGKCatalogEntry(
            doc_id="kntt_lich_su_10_2025",
            title="Lịch sử 10 - Kết nối tri thức với cuộc sống",
            subject="lich_su",
            grade=10,
            local_filename="kntt_lich_su_10_2025.pdf",
        ),
        SGKCatalogEntry(
            doc_id="kntt_lich_su_11_2025",
            title="Lịch sử 11 - Kết nối tri thức với cuộc sống",
            subject="lich_su",
            grade=11,
            local_filename="kntt_lich_su_11_2025.pdf",
        ),
        SGKCatalogEntry(
            doc_id="kntt_lich_su_12_2025",
            title="Lịch sử 12 - Kết nối tri thức với cuộc sống",
            subject="lich_su",
            grade=12,
            local_filename="kntt_lich_su_12_2025.pdf",
        ),
        SGKCatalogEntry(
            doc_id="kntt_dia_ly_12_2025",
            title="Địa lí 12 - Kết nối tri thức với cuộc sống",
            subject="dia_ly",
            grade=12,
            local_filename="kntt_dia_ly_12_2025.pdf",
        ),
        SGKCatalogEntry(
            doc_id="kntt_ktpl_12_2025",
            title="Giáo dục Kinh tế và Pháp luật 12 - Kết nối tri thức với cuộc sống",
            subject="gdcd",
            grade=12,
            local_filename="kntt_ktpl_12_2025.pdf",
        ),
        SGKCatalogEntry(
            doc_id="vn_admin_units_2025",
            title="Văn bản sắp xếp đơn vị hành chính Việt Nam 2025",
            subject="dia_ly",
            grade=0,
            series="Văn bản quy phạm pháp luật",
            circular_ref="Nghị quyết sắp xếp ĐVHC 2025 & Thông tư 17/2025/TT-BGDĐT",
            source_url="https://vanban.chinhphu.vn",
            local_filename="vn_admin_units_2025.txt",
        ),
        SGKCatalogEntry(
            doc_id="canh_dieu_lich_su_12_2025",
            title="Lịch sử 12 - Bộ sách Cánh Diều (đối chiếu)",
            subject="lich_su",
            grade=12,
            series=OFFICIAL_CANH_DIEU_SERIES,
            circular_ref=OFFICIAL_CIRCULAR,
            source_url=OFFICIAL_CANH_DIEU_URL,
            local_filename="canh_dieu_lich_su_12_2025.pdf",
        ),
        SGKCatalogEntry(
            doc_id="canh_dieu_dia_ly_12_2025",
            title="Địa lí 12 - Bộ sách Cánh Diều (đối chiếu)",
            subject="dia_ly",
            grade=12,
            series=OFFICIAL_CANH_DIEU_SERIES,
            circular_ref=OFFICIAL_CIRCULAR,
            source_url=OFFICIAL_CANH_DIEU_URL,
            local_filename="canh_dieu_dia_ly_12_2025.pdf",
        ),
    ]
    return SGKManifest(entries=entries)


def verify_gitignore_hygiene(repo_root: str | Path) -> list[str]:
    """Verify `.gitignore` blocks raw SGK PDFs and SQLite RAG databases from Git commits."""
    gitignore = Path(repo_root) / ".gitignore"
    required_patterns = ["data/sgk_pdfs/", "data/sgk_rag/", "*.pdf", "*.sqlite3"]
    if not gitignore.exists():
        return required_patterns
    content = gitignore.read_text(encoding="utf-8")
    return [pat for pat in required_patterns if pat not in content]


def extract_pages_from_file(file_path: Path) -> list[tuple[int, str]]:
    """Extract `(page_num, text)` tuples from local `.pdf`, `.txt`, or `.md` files."""
    suffix = file_path.suffix.lower()
    if suffix in (".txt", ".md"):
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        raw_pages = re.split(r"(?m)^---\s*PAGE\s+\d+\s*---\s*$", text)
        return [(idx + 1, p.strip()) for idx, p in enumerate(raw_pages) if p.strip()]

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "Reading local PDF files requires `pypdf`. Install with `pip install -e '.[rag]'`."
            ) from exc
        reader = PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append((idx, extracted))
        return pages

    return []


def chunk_page_text(
    text: str,
    *,
    chunk_chars: int = 900,
    overlap_chars: int = 150,
) -> list[str]:
    """Split text into overlapping sentence/paragraph-aware chunks."""
    cleaned = re.sub(r"[ \t]+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            boundary = max(cleaned.rfind("\n", start, end), cleaned.rfind(". ", start, end))
            if boundary > start + chunk_chars // 2:
                end = boundary + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def _infer_chapter(text: str, fallback: str = "Nội dung chung") -> str:
    m = re.search(r"(?m)^(Chương\s+\w+[^\n]{0,80}|Bài\s+\d+[^\n]{0,80}|Chủ\s+đề\s+\d+[^\n]{0,80})", text)
    return m.group(1).strip() if m else fallback


def _infer_subject_from_filename(filename: str) -> str:
    low = filename.lower()
    if any(k in low for k in ("lich_su", "lichsu", "history")):
        return "lich_su"
    if any(k in low for k in ("dia_ly", "diali", "dialy", "geography", "admin_units")):
        return "dia_ly"
    if any(k in low for k in ("gdcd", "ktpl", "cong_dan", "phap_luat")):
        return "gdcd"
    if "toan" in low:
        return "toan"
    if "vat_ly" in low or "vatli" in low:
        return "vat_ly"
    if "hoa" in low:
        return "hoa_hoc"
    if "sinh" in low:
        return "sinh_hoc"
    return "general"


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[SGKChunk, float]]],
    *,
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[SGKChunk, float]]:
    """Combine multiple ranked candidate lists via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    chunk_by_id: dict[str, SGKChunk] = {}

    for ranked in ranked_lists:
        for rank_idx, (chunk, _raw_score) in enumerate(ranked, start=1):
            chunk_by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k + rank_idx))

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
    return [(chunk_by_id[cid], float(score)) for cid, score in ordered]


def format_for_vme11_prompt(hits: list[SGKChunk]) -> str:
    """Sanitize retrieved chunks and wrap them inside VME-1.1 `<untrusted_rag_context>` fences."""
    if not hits:
        return ""
    passages = [
        {
            "citation": sanitize_untrusted_text(ch.citation_label()),
            "content": sanitize_untrusted_text(ch.content),
        }
        for ch in hits
    ]
    return wrap_untrusted_rag_context(passages)


def _row_to_chunk(r: sqlite3.Row) -> SGKChunk:
    return SGKChunk(
        chunk_id=r["chunk_id"],
        doc_id=r["doc_id"],
        subject=r["subject"],
        grade=int(r["grade"]),
        title=r["title"],
        chapter=r["chapter"],
        page_num=int(r["page_num"]),
        circular_ref=r["circular_ref"],
        source_url=r["source_url"],
        content=r["content"],
        sha256=r["sha256"],
    )


class SGKRAGStore:
    """Pluggable Hybrid RAG Store (offline SQLite FTS5 default + optional Dense Embeddings + Rerank)."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        embed_provider: str = "none",
        embed_model: str = "",
        rerank_provider: str = "none",
        rerank_model: str = "",
        embed_fn: EmbedFn | None = None,
        rerank_fn: RerankFn | None = None,
        azure_base_url: str | None = None,
        azure_api_key: str | None = None,
        openrouter_api_key: str | None = None,
        rrf_k: int = 60,
        rrf_top_n: int = 20,
        timeout_s: float = 30.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.embed_fn = embed_fn
        self.rerank_fn = rerank_fn
        self.embed_provider = "custom" if (embed_fn is not None and embed_provider == "none") else embed_provider
        self.rerank_provider = "custom" if (rerank_fn is not None and rerank_provider == "none") else rerank_provider

        if embed_model:
            self.embed_model = embed_model
        elif self.embed_provider == "azure_cohere":
            self.embed_model = DEFAULT_AZURE_EMBED_MODEL
        elif self.embed_provider == "openrouter":
            self.embed_model = DEFAULT_OPENROUTER_EMBED_MODEL
        elif self.embed_provider == "custom":
            self.embed_model = "custom-embed"
        else:
            self.embed_model = ""

        if rerank_model:
            self.rerank_model = rerank_model
        elif self.rerank_provider == "azure_cohere":
            self.rerank_model = DEFAULT_AZURE_RERANK_MODEL
        elif self.rerank_provider == "openrouter":
            self.rerank_model = DEFAULT_OPENROUTER_RERANK_MODEL
        elif self.rerank_provider == "custom":
            self.rerank_model = "custom-rerank"
        else:
            self.rerank_model = ""

        self._azure_base_url = azure_base_url
        self._azure_api_key = azure_api_key
        self._openrouter_api_key = openrouter_api_key
        self.rrf_k = rrf_k
        self.rrf_top_n = rrf_top_n
        self.timeout_s = timeout_s
        self._http_client: httpx.Client | None = None
        self._init_schema()

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.Client(
                timeout=httpx.Timeout(self.timeout_s, connect=10.0),
            )
        return self._http_client

    def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            self._http_client.close()
            self._http_client = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    grade INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    chapter TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    circular_ref TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sha256 TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    subject UNINDEXED,
                    title,
                    chapter,
                    content,
                    tokenize='unicode61 remove_diacritics 0'
                );

                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    chunk_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (chunk_id, model_name)
                );

                CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_model
                ON chunk_embeddings (model_name, chunk_id);
                """
            )

    def _get_azure_credentials(self) -> tuple[str, str]:
        raw_base = self._azure_base_url or _resolve_secret("TEACHER_1_BASE_URL")
        key = self._azure_api_key or _resolve_secret("TEACHER_1_API_KEY")
        if not raw_base or not key:
            raise RuntimeError("Missing Azure endpoint or key (`TEACHER_1_BASE_URL` / `TEACHER_1_API_KEY`).")
        return _extract_url_root(raw_base), key

    def _get_openrouter_key(self) -> str:
        key = self._openrouter_api_key or _resolve_secret("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Missing OpenRouter API key (`OPENROUTER_API_KEY`).")
        return key

    def _post_with_retry(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        max_retries: int = 3,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        client = self._get_http_client()
        for attempt in range(max_retries):
            try:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"HTTP request to {url} failed after {max_retries} attempts: {last_exc}")

    def embed_texts(self, texts: list[str], *, input_type: str = "search_document") -> list[list[float]]:
        """Embed a batch of texts using the configured provider (`azure_cohere`, `openrouter`, or `custom`)."""
        if not texts:
            return []
        if self.embed_fn is not None:
            return self.embed_fn(texts, input_type)
        if self.embed_provider == "azure_cohere":
            root, key = self._get_azure_credentials()
            data = self._post_with_retry(
                f"{root}/providers/cohere/v2/embed",
                headers={
                    "Content-Type": "application/json",
                    "api-key": key,
                    "Authorization": f"Bearer {key}",
                },
                payload={
                    "model": self.embed_model,
                    "texts": texts,
                    "input_type": input_type,
                    "embedding_types": ["float"],
                },
            )
            return [list(map(float, vec)) for vec in data["embeddings"]["float"]]
        if self.embed_provider == "openrouter":
            key = self._get_openrouter_key()
            data = self._post_with_retry(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                payload={
                    "model": self.embed_model,
                    "input": texts,
                },
            )
            items = sorted(data["data"], key=lambda item: int(item.get("index", 0)))
            return [list(map(float, item["embedding"])) for item in items]
        raise RuntimeError(f"Cannot embed texts with embed_provider={self.embed_provider!r}.")

    def rerank_documents(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        """Rerank candidate passages using `azure_cohere`, `openrouter`, or `custom` reranker."""
        if not documents or top_n <= 0:
            return []
        bounded_top_n = min(top_n, len(documents))
        if self.rerank_fn is not None:
            return self.rerank_fn(query, documents, bounded_top_n)
        if self.rerank_provider == "azure_cohere":
            root, key = self._get_azure_credentials()
            data = self._post_with_retry(
                f"{root}/providers/cohere/v2/rerank",
                headers={
                    "Content-Type": "application/json",
                    "api-key": key,
                    "Authorization": f"Bearer {key}",
                },
                payload={
                    "model": self.rerank_model,
                    "query": query,
                    "documents": documents,
                    "top_n": bounded_top_n,
                },
            )
            return [(int(r["index"]), float(r["relevance_score"])) for r in data.get("results", [])]
        if self.rerank_provider == "openrouter":
            key = self._get_openrouter_key()
            data = self._post_with_retry(
                "https://openrouter.ai/api/v1/rerank",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                payload={
                    "model": self.rerank_model,
                    "query": query,
                    "documents": documents,
                    "top_n": bounded_top_n,
                },
            )
            return [(int(r["index"]), float(r["relevance_score"])) for r in data.get("results", [])]
        raise RuntimeError(f"Cannot rerank with rerank_provider={self.rerank_provider!r}.")

    def upsert_chunks(self, chunks: list[SGKChunk]) -> int:
        if not chunks:
            return 0
        with self._connect() as conn:
            for ch in chunks:
                conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (ch.chunk_id,))
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (ch.chunk_id,))
                conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ?", (ch.chunk_id,))
                conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, subject, grade, title, chapter,
                        page_num, circular_ref, source_url, content, sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.subject,
                        ch.grade,
                        ch.title,
                        ch.chapter,
                        ch.page_num,
                        ch.circular_ref,
                        ch.source_url,
                        ch.content,
                        ch.sha256,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, subject, title, chapter, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (ch.chunk_id, ch.subject, ch.title, ch.chapter, ch.content),
                )
        return len(chunks)

    def upsert_embeddings(
        self,
        chunk_ids: list[str],
        vectors: list[list[float]] | np.ndarray,
        model_name: str,
    ) -> int:
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must have the same length.")
        if not chunk_ids:
            return 0
        with self._connect() as conn:
            for cid, vec in zip(chunk_ids, vectors):
                arr = np.asarray(vec, dtype=np.float32)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunk_embeddings (chunk_id, model_name, dim, vector)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cid, model_name, int(arr.shape[0]), arr.tobytes()),
                )
        return len(chunk_ids)

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
            return int(row["n"]) if row else 0

    def count_embeddings(self, model_name: str | None = None) -> int:
        target = model_name or self.embed_model
        if not target:
            return 0
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM chunk_embeddings WHERE model_name = ?",
                (target,),
            ).fetchone()
            return int(row["n"]) if row else 0

    def get_all_chunks(self, *, subject: str | None = None) -> list[SGKChunk]:
        sql = "SELECT * FROM chunks"
        params: list[Any] = []
        if subject:
            sql += " WHERE subject = ?"
            params.append(subject)
        sql += " ORDER BY chunk_id"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def index_embeddings(
        self,
        *,
        batch_size: int = 32,
        model_name: str | None = None,
        force: bool = False,
    ) -> int:
        """Compute and persist dense embeddings for chunks missing vectors for `model_name`."""
        target_model = model_name or self.embed_model
        if not target_model or (self.embed_provider == "none" and self.embed_fn is None):
            raise RuntimeError("No embedder configured on SGKRAGStore.")

        with self._connect() as conn:
            if force:
                rows = conn.execute("SELECT chunk_id, title, chapter, content FROM chunks ORDER BY chunk_id").fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.title, c.chapter, c.content
                    FROM chunks c
                    LEFT JOIN chunk_embeddings e
                      ON e.chunk_id = c.chunk_id AND e.model_name = ?
                    WHERE e.chunk_id IS NULL
                    ORDER BY c.chunk_id
                    """,
                    (target_model,),
                ).fetchall()

        if not rows:
            return 0

        indexed = 0
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            batch_ids = [str(r["chunk_id"]) for r in batch]
            batch_texts = [f"{r['title']} - {r['chapter']}\n{r['content']}" for r in batch]
            vecs = self.embed_texts(batch_texts, input_type="search_document")
            indexed += self.upsert_embeddings(batch_ids, vecs, target_model)
        return indexed

    def search_fts5(
        self,
        query: str,
        *,
        subject: str | None = None,
        top_k: int = 20,
    ) -> list[tuple[SGKChunk, float]]:
        tokens = [t for t in re.findall(r"[\w\u00C0-\u1EF9]+", query) if len(t) >= 2]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens[:16])

        sql = """
            SELECT c.*, (-bm25(chunks_fts)) AS bm25_score
            FROM chunks_fts f
            JOIN chunks c ON c.chunk_id = f.chunk_id
            WHERE chunks_fts MATCH ?
        """
        params: list[Any] = [fts_query]
        if subject:
            sql += " AND c.subject = ?"
            params.append(subject)
        sql += " ORDER BY bm25(chunks_fts) LIMIT ?"
        params.append(top_k)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [(_row_to_chunk(r), float(r["bm25_score"])) for r in rows]

    def search_dense(
        self,
        query: str,
        *,
        subject: str | None = None,
        top_k: int = 20,
        model_name: str | None = None,
    ) -> list[tuple[SGKChunk, float]]:
        target_model = model_name or self.embed_model
        if not target_model or (self.embed_provider == "none" and self.embed_fn is None):
            return []

        sql = """
            SELECT c.*, e.dim, e.vector
            FROM chunk_embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            WHERE e.model_name = ?
        """
        params: list[Any] = [target_model]
        if subject:
            sql += " AND c.subject = ?"
            params.append(subject)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        q_vecs = self.embed_texts([query], input_type="search_query")
        if not q_vecs:
            return []
        q_arr = np.asarray(q_vecs[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm <= 1e-12:
            return []
        q_unit = q_arr / q_norm

        chunks: list[SGKChunk] = []
        mat_rows: list[np.ndarray] = []
        for r in rows:
            vec = np.frombuffer(r["vector"], dtype=np.float32)
            if vec.shape[0] != q_unit.shape[0]:
                continue
            chunks.append(_row_to_chunk(r))
            mat_rows.append(vec)

        if not mat_rows:
            return []

        mat = np.vstack(mat_rows)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        sims = (mat / norms) @ q_unit

        k = min(top_k, len(chunks))
        top_idx = np.argsort(-sims)[:k]
        return [(chunks[int(i)], float(sims[int(i)])) for i in top_idx]

    def search_with_scores(
        self,
        query: str,
        *,
        subject: str | None = None,
        top_k: int = 4,
    ) -> list[tuple[SGKChunk, float]]:
        """Run offline FTS5 or Hybrid (FTS5 + Dense RRF + optional Rerank) retrieval."""
        if top_k <= 0:
            return []

        use_dense = self.embed_provider != "none" or self.embed_fn is not None
        use_rerank = self.rerank_provider != "none" or self.rerank_fn is not None

        if not use_dense and not use_rerank:
            return self.search_fts5(query, subject=subject, top_k=top_k)

        candidate_n = max(self.rrf_top_n, top_k)
        ranked_lists: list[list[tuple[SGKChunk, float]]] = []
        fts_hits = self.search_fts5(query, subject=subject, top_k=candidate_n)
        if fts_hits:
            ranked_lists.append(fts_hits)

        if use_dense:
            dense_hits = self.search_dense(query, subject=subject, top_k=candidate_n)
            if dense_hits:
                ranked_lists.append(dense_hits)

        if not ranked_lists:
            return []

        fused = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k, top_n=candidate_n)
        if not use_rerank:
            return fused[:top_k]

        candidates = [ch for ch, _ in fused]
        docs = [
            f"{ch.title} ({ch.chapter})\n{sanitize_untrusted_text(ch.content)[:3500]}"
            for ch in candidates
        ]
        reranked = self.rerank_documents(query, docs, top_n=min(top_k, len(candidates)))
        if not reranked:
            return fused[:top_k]

        results: list[tuple[SGKChunk, float]] = []
        seen_idx: set[int] = set()
        for idx, rel_score in reranked:
            if 0 <= idx < len(candidates) and idx not in seen_idx:
                seen_idx.add(idx)
                results.append((candidates[idx], float(rel_score)))
        return results[:top_k]

    def search(
        self,
        query: str,
        *,
        subject: str | None = None,
        top_k: int = 4,
    ) -> list[SGKChunk]:
        return [ch for ch, _ in self.search_with_scores(query, subject=subject, top_k=top_k)]

    def format_for_vme11_prompt(self, hits: list[SGKChunk]) -> str:
        """Sanitize and wrap retrieved chunks for VME-1.1 `<untrusted_rag_context>` prompts."""
        return format_for_vme11_prompt(hits)

    def format_grounded_context(
        self,
        query: str,
        *,
        subject: str | None = None,
        top_k: int = 3,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return formatted RAG context string + structured citations for Grounded-QA."""
        hits = self.search(query, subject=subject, top_k=top_k)
        if not hits:
            return "", []
        blocks: list[str] = []
        citations: list[dict[str, Any]] = []
        for idx, ch in enumerate(hits, start=1):
            label = sanitize_untrusted_text(ch.citation_label())
            clean_content = sanitize_untrusted_text(ch.content)
            blocks.append(f"--- Nguồn {idx} {label} ---\n{clean_content}")
            citations.append(
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "title": ch.title,
                    "chapter": ch.chapter,
                    "page_num": ch.page_num,
                    "circular_ref": ch.circular_ref,
                    "source_url": ch.source_url,
                }
            )
        return "\n\n".join(blocks), citations


def index_local_directory(
    input_dir: str | Path,
    db_path: str | Path,
    manifest_path: str | Path | None = None,
    chunk_chars: int = 900,
    overlap_chars: int = 150,
) -> dict[str, Any]:
    """Ingest locally downloaded SGK files (PDF/TXT/MD) into SQLite FTS5 RAG store."""
    src_dir = Path(input_dir)
    if not src_dir.exists():
        raise FileNotFoundError(
            f"Local SGK directory '{src_dir}' not found. Download free official textbooks "
            f"from {OFFICIAL_PORTAL_URL} into this folder first."
        )

    manifest_map: dict[str, SGKCatalogEntry] = {}
    if manifest_path and Path(manifest_path).exists():
        raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for item in raw.get("entries", []):
            entry = SGKCatalogEntry(**item)
            if entry.local_filename:
                manifest_map[entry.local_filename] = entry

    store = SGKRAGStore(db_path)
    files_indexed = 0
    chunks_indexed = 0

    for file_path in sorted(src_dir.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in (".pdf", ".txt", ".md"):
            continue
        meta = manifest_map.get(file_path.name)
        doc_id = meta.doc_id if meta else file_path.stem
        subject = meta.subject if meta else _infer_subject_from_filename(file_path.name)
        grade = meta.grade if meta else 12
        title = meta.title if meta else f"{file_path.stem} ({OFFICIAL_SERIES})"
        circular_ref = meta.circular_ref if meta else OFFICIAL_CIRCULAR
        source_url = meta.source_url if meta else OFFICIAL_PORTAL_URL

        pages = extract_pages_from_file(file_path)
        file_chunks: list[SGKChunk] = []
        current_chapter = "Nội dung chung"
        for page_num, page_text in pages:
            current_chapter = _infer_chapter(page_text, fallback=current_chapter)
            for idx, piece in enumerate(
                chunk_page_text(page_text, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
            ):
                cid = f"{doc_id}_p{page_num}_c{idx}"
                file_chunks.append(
                    SGKChunk(
                        chunk_id=cid,
                        doc_id=doc_id,
                        subject=subject,
                        grade=grade,
                        title=title,
                        chapter=current_chapter,
                        page_num=page_num,
                        circular_ref=circular_ref,
                        source_url=source_url,
                        content=piece,
                    )
                )

        if file_chunks:
            store.upsert_chunks(file_chunks)
            files_indexed += 1
            chunks_indexed += len(file_chunks)

    return {
        "input_dir": str(src_dir),
        "db_path": str(db_path),
        "files_indexed": files_indexed,
        "chunks_indexed": chunks_indexed,
        "total_chunks_in_db": store.count_chunks(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build copyright-safe local SGK RAG store for VME-1.0 / VME-1.1.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-manifest", help="Write metadata-only KNTT 2025 manifest template.")
    p_init.add_argument("--out", required=True, help="Output JSON path for manifest.")

    p_idx = sub.add_parser("index", help="Index locally downloaded SGK files into SQLite FTS5.")
    p_idx.add_argument("--input-dir", required=True, help="Directory with local PDF/TXT/MD textbooks.")
    p_idx.add_argument("--db-path", required=True, help="Output SQLite FTS5 path.")
    p_idx.add_argument("--manifest", default="", help="Optional manifest JSON path.")
    p_idx.add_argument("--chunk-chars", type=int, default=900)
    p_idx.add_argument("--overlap-chars", type=int, default=150)

    p_q = sub.add_parser("query", help="Search the local SGK RAG database.")
    p_q.add_argument("--db-path", required=True)
    p_q.add_argument("--q", required=True)
    p_q.add_argument("--subject", default="")
    p_q.add_argument("--top-k", type=int, default=3)
    p_q.add_argument("--embed-provider", default="none", choices=["none", "azure_cohere", "openrouter"])
    p_q.add_argument("--embed-model", default="")
    p_q.add_argument("--rerank-provider", default="none", choices=["none", "azure_cohere", "openrouter"])
    p_q.add_argument("--rerank-model", default="")

    args = parser.parse_args()

    if args.command == "init-manifest":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(default_kntt_2025_manifest().to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Wrote metadata-only manifest to {out}")
        return 0

    if args.command == "index":
        summary = index_local_directory(
            input_dir=args.input_dir,
            db_path=args.db_path,
            manifest_path=args.manifest or None,
            chunk_chars=args.chunk_chars,
            overlap_chars=args.overlap_chars,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "query":
        store = SGKRAGStore(
            args.db_path,
            embed_provider=args.embed_provider,
            embed_model=args.embed_model,
            rerank_provider=args.rerank_provider,
            rerank_model=args.rerank_model,
        )
        ctx, cites = store.format_grounded_context(
            args.q,
            subject=args.subject or None,
            top_k=args.top_k,
        )
        print(json.dumps({"citations": cites, "context": ctx}, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
