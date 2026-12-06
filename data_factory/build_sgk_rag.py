"""Copyright-Compliant Local SGK RAG Builder (`build_sgk_rag.py`).

Open-Source Hygiene Rule:
  - This repository NEVER stores or commits copyrighted NXBGDVN PDFs or verbatim textbook text.
  - Researchers download the official free digital textbooks ("Kết nối tri thức với cuộc sống",
    updated per Thông tư 17/2025/TT-BGDĐT) directly from `https://taphuan.nxbgd.vn` into a
    git-ignored local directory (`data/sgk_pdfs/`) and run this script to build a local
    SQLite FTS5 Grounded-QA RAG store (`data/sgk_rag/sgk_kntt_2025.sqlite3`).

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
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

OFFICIAL_PORTAL_URL = "https://taphuan.nxbgd.vn"
OFFICIAL_CANH_DIEU_URL = "https://www.hoc10.vn/tu-sach/"
OFFICIAL_SERIES = "Kết nối tri thức với cuộc sống"
OFFICIAL_CANH_DIEU_SERIES = "Cánh Diều (VEPIC)"
OFFICIAL_CIRCULAR = "Thông tư 17/2025/TT-BGDĐT"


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
    """Single grounded passage stored in the local SQLite FTS5 RAG index."""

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
        # Support optional `--- PAGE N ---` markers in pre-extracted local text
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
            # Prefer breaking on paragraph or sentence boundary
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


class SGKRAGStore:
    """Local SQLite FTS5 full-text RAG store with BM25 ranking and source citations."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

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
                """
            )

    def upsert_chunks(self, chunks: list[SGKChunk]) -> int:
        if not chunks:
            return 0
        with self._connect() as conn:
            for ch in chunks:
                conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (ch.chunk_id,))
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (ch.chunk_id,))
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

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
            return int(row["n"]) if row else 0

    def search(
        self,
        query: str,
        *,
        subject: str | None = None,
        top_k: int = 4,
    ) -> list[SGKChunk]:
        tokens = [t for t in re.findall(r"[\w\u00C0-\u1EF9]+", query) if len(t) >= 2]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens[:16])

        sql = """
            SELECT c.*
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

        return [
            SGKChunk(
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
            for r in rows
        ]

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
            label = ch.citation_label()
            blocks.append(f"--- Nguồn {idx} {label} ---\n{ch.content}")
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
    parser = argparse.ArgumentParser(description="Build copyright-safe local SGK RAG store for VME-1.0.")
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
        store = SGKRAGStore(args.db_path)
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
