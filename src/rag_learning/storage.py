"""SQLite metadata/chunk store plus a Chroma adapter containing only vector data."""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

from .models import Chunk, Document, DocumentChunkPage

# Store per-chunk lengths in the preview index. SQLite length() stops at NUL,
# so mark just those rows for a Python len() fallback when aggregating.
_PREVIEW_LENGTH = "CASE WHEN instr(text, char(0)) = 0 THEN length(text) END"


def _simple_casefold(text: str) -> str:
    """Match the preview's Unicode /iu search without expanding ß to ss or İ to i + dot."""
    folded = text.casefold()
    if len(folded) == len(text):
        return folded
    result = []
    for char in text:
        simple = char.casefold()
        if len(simple) != 1:
            simple = char.lower()
        result.append(simple if len(simple) == 1 else char)
    return "".join(result)


class VectorIndexError(RuntimeError):
    """The active vector index cannot complete a query and needs verification."""


class SQLiteRepository:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                f"""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    page_number INTEGER,
                    chunk_index INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_preview
                    ON chunks(document_id, chunk_index, page_number, {_PREVIEW_LENGTH});
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def add_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (
                    document.document_id, document.filename, document.stored_path,
                    document.size_bytes, document.created_at,
                ),
            )
            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        chunk.chunk_id, chunk.document_id, chunk.source,
                        chunk.text, chunk.page_number, index,
                    )
                    for index, chunk in enumerate(chunks)
                ],
            )

    def list_documents(self) -> list[Document]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT d.*, COUNT(c.chunk_id) AS chunk_count FROM documents d
                   LEFT JOIN chunks c USING(document_id)
                   GROUP BY d.document_id ORDER BY d.created_at DESC"""
            ).fetchall()
        return [self._document(row) for row in rows]

    def get_document(self, document_id: str) -> Document | None:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT d.*, COUNT(c.chunk_id) AS chunk_count FROM documents d
                   LEFT JOIN chunks c USING(document_id)
                   WHERE d.document_id = ? GROUP BY d.document_id""",
                (document_id,),
            ).fetchone()
        return self._document(row) if row else None

    def delete_document(self, document_id: str) -> list[Chunk]:
        chunks = self.chunks_for_document(document_id)
        with self._connect() as connection:
            connection.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return chunks

    def chunks_for_document(self, document_id: str) -> list[Chunk]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index", (document_id,)
            ).fetchall()
        return [self._chunk(row) for row in rows]

    def document_chunk_page(
        self, document_id: str, page: int, page_size: int, query: str,
    ) -> DocumentChunkPage | None:
        needle = _simple_casefold(query)
        has_case = needle.upper() != needle.lower()

        def matches(text: str, number: int | None) -> bool:
            return (
                (number is not None and needle in f"第 {number} 页")
                or needle in text
                or (has_case and needle in _simple_casefold(text))
            )

        with self._connect() as connection:
            # A concurrent reparse must not mix old totals with a new page of text.
            connection.execute("BEGIN")
            document = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,),
            ).fetchone()
            if document is None:
                return None
            connection.create_function("char_count", 1, len, deterministic=True)
            connection.create_function("chunk_matches", 2, matches, deterministic=True)
            predicate = "chunk_matches(text, page_number)" if needle else "1"
            size = f"COALESCE({_PREVIEW_LENGTH}, char_count(text))"
            stats = connection.execute(
                f"""SELECT COUNT(*) AS chunk_count, COUNT(*) FILTER (WHERE {predicate}) AS matched,
                           COALESCE(SUM({size}), 0) AS total_chars,
                           MIN({size}) AS min_chars, MAX({size}) AS max_chars,
                           MAX(page_number) AS max_page
                    FROM chunks INDEXED BY idx_chunks_preview WHERE document_id = ?""",
                (document_id,),
            ).fetchone()
            last_page = max(1, (stats["matched"] + page_size - 1) // page_size)
            page = min(page, last_page)
            rows = []
            if stats["matched"]:
                rows = connection.execute(
                    f"""SELECT * FROM chunks WHERE document_id = ? AND {predicate}
                        ORDER BY chunk_index LIMIT ? OFFSET ?""",
                    (document_id, page_size, (page - 1) * page_size),
                ).fetchall()
        return DocumentChunkPage(
            document=self._document(document, chunk_count=stats["chunk_count"]),
            total_chars=stats["total_chars"], min_chars=stats["min_chars"],
            max_chars=stats["max_chars"], max_page=stats["max_page"],
            matched_count=stats["matched"], page=page,
            chunks=[(row["chunk_index"], self._chunk(row)) for row in rows],
        )

    def all_chunks(self) -> list[Chunk]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT c.*, d.filename AS source FROM chunks c
                   JOIN documents d USING(document_id)
                   ORDER BY d.created_at, c.chunk_index"""
            ).fetchall()
        return [self._chunk(row, source=row["source"]) for row in rows]

    _SQLITE_IN_BATCH_SIZE = 500

    def existing_document_ids(self, document_ids: Sequence[str]) -> set[str]:
        """Read only document identities, including documents without any chunks."""
        unique_ids = list(dict.fromkeys(document_ids))
        if not unique_ids:
            return set()
        existing: set[str] = set()
        with self._connect() as connection:
            for start in range(0, len(unique_ids), self._SQLITE_IN_BATCH_SIZE):
                batch = unique_ids[start : start + self._SQLITE_IN_BATCH_SIZE]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT document_id FROM documents WHERE document_id IN ({placeholders})",
                    batch,
                ).fetchall()
                existing.update(row["document_id"] for row in rows)
        return existing

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return {}
        results: dict[str, Chunk] = {}
        with self._connect() as connection:
            for start in range(0, len(unique_ids), self._SQLITE_IN_BATCH_SIZE):
                batch = unique_ids[start : start + self._SQLITE_IN_BATCH_SIZE]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"""SELECT c.*, d.filename AS source FROM chunks c
                        JOIN documents d USING(document_id)
                        WHERE c.chunk_id IN ({placeholders})""",
                    batch,
                ).fetchall()
                for row in rows:
                    results[row["chunk_id"]] = self._chunk(row, source=row["source"])
        return results

    def get_index_fingerprint(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM settings WHERE key='embedding_fingerprint'"
            ).fetchone()
        return row["value"] if row else None

    def set_index_fingerprint(self, fingerprint: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO settings(key, value) VALUES('embedding_fingerprint', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (fingerprint,),
            )

    def get_index_collection_name(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM settings WHERE key='index_collection_name'"
            ).fetchone()
        return row["value"] if row else None

    def is_index_dirty(self) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM settings WHERE key='index_dirty'"
            ).fetchone()
        return row is not None and row["value"] != "0"

    def set_index_dirty(self, dirty: bool) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO settings(key, value) VALUES('index_dirty', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                ("1" if dirty else "0",),
            )

    def set_index_state(self, fingerprint: str, collection_name: str) -> None:
        """Commit a verified index and clear incomplete-mutation state atomically."""
        with self._connect() as connection:
            connection.executemany(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [
                    ("embedding_fingerprint", fingerprint),
                    ("index_collection_name", collection_name),
                    ("index_dirty", "0"),
                ],
            )

    def replace_chunks_and_index_state(
        self, chunks: Sequence[Chunk], fingerprint: str, collection_name: str,
    ) -> None:
        """Commit reparsed text and its verified vector collection in one transaction."""
        positions: dict[str, int] = {}
        rows = []
        for chunk in chunks:
            index = positions.get(chunk.document_id, 0)
            positions[chunk.document_id] = index + 1
            rows.append((chunk.chunk_id, chunk.document_id, chunk.source,
                         chunk.text, chunk.page_number, index))
        with self._connect() as connection:
            connection.execute("DELETE FROM chunks")
            connection.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)", rows)
            connection.executemany(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [("embedding_fingerprint", fingerprint),
                 ("index_collection_name", collection_name), ("index_dirty", "0")],
            )

    @staticmethod
    def _document(row: sqlite3.Row, *, chunk_count: int | None = None) -> Document:
        return Document(
            document_id=row["document_id"],
            filename=row["filename"],
            stored_path=row["stored_path"],
            size_bytes=row["size_bytes"],
            chunk_count=row["chunk_count"] if chunk_count is None else chunk_count,
            created_at=row["created_at"],
        )

    @staticmethod
    def _chunk(row: sqlite3.Row, source: str | None = None) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            source=source or row["source"],
            text=row["text"],
            page_number=row["page_number"],
        )


class ChromaVectorStore:
    _ID_PAGE_SIZE = 1000

    def __init__(
        self, persist_dir: Path, fingerprint: str, *, collection_name: str | None = None
    ):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "ChromaDB is required. Install project dependencies with `pip install -e .`."
            ) from exc
        # Chroma keys its shared systems by the literal directory string. Resolve
        # aliases so one physical directory cannot acquire independent caches.
        persist_dir = persist_dir.resolve()
        persist_dir.mkdir(parents=True, exist_ok=True)
        collection_suffix = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._closed = False
        try:
            if collection_name is not None:
                # A persisted pointer must never silently become an empty index.
                self._collection = self._client.get_collection(name=collection_name)
            else:
                self._collection = self._client.get_or_create_collection(
                    name=f"rag_chunks_{collection_suffix}", metadata={"hnsw:space": "cosine"}
                )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Release this client's shared system reference when the installed API supports it."""
        if self._closed:
            return
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
        self._closed = True

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        batch_size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=[list(vector) for vector in embeddings[start : start + batch_size]],
                metadatas=[
                    {"document_id": chunk.document_id, "source": chunk.source} for chunk in batch
                ],
            )

    def query(
        self, embedding: Sequence[float], limit: int, *, document_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        from chromadb.errors import ChromaError

        if document_ids is not None and not document_ids:
            return []
        filters = (
            {"where": {"document_id": {"$in": list(document_ids)}}}
            if document_ids is not None else {}
        )
        try:
            result = self._collection.query(
                query_embeddings=[list(embedding)], n_results=limit, **filters,
            )
        except ChromaError as exc:
            raise VectorIndexError("The vector index could not complete the query") from exc
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return list(zip(ids, distances, strict=False))

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            batch_size = self._client.get_max_batch_size()
            for start in range(0, len(chunk_ids), batch_size):
                self._collection.delete(ids=list(chunk_ids[start : start + batch_size]))

    def count(self) -> int:
        return int(self._collection.count())

    def matches_chunk_ids(self, chunk_ids: Sequence[str]) -> bool:
        """Verify the complete ID set without loading embeddings or documents."""
        remaining = set(chunk_ids)
        count = int(self._collection.count())
        if len(remaining) != len(chunk_ids) or count != len(remaining):
            return False
        for offset in range(0, count, self._ID_PAGE_SIZE):
            limit = min(self._ID_PAGE_SIZE, count - offset)
            ids = self._collection.get(limit=limit, offset=offset, include=[])["ids"]
            page_ids = set(ids)
            if len(ids) != limit or len(page_ids) != limit or not page_ids.issubset(remaining):
                return False
            remaining.difference_update(page_ids)
        return not remaining and int(self._collection.count()) == count

    def replace(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        commit: Callable[[str], None],
    ) -> None:
        """Build and verify a fresh collection before durably selecting it.

        ``commit`` must atomically persist the collection name and fingerprint.
        The caller serializes this operation with other access to the store.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        expected_ids = {chunk.chunk_id for chunk in chunks}
        if len(expected_ids) != len(chunks):
            raise ValueError("Replacement chunks must have unique IDs")

        old_collection = self._collection
        staging = self._client.create_collection(
            name=f"rag_chunks_{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
        )
        try:
            batch_size = self._client.get_max_batch_size()
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                staging.upsert(
                    ids=[chunk.chunk_id for chunk in batch],
                    embeddings=[list(vector) for vector in embeddings[start : start + batch_size]],
                    metadatas=[
                        {"document_id": chunk.document_id, "source": chunk.source}
                        for chunk in batch
                    ],
                )
            count = int(staging.count())
            actual_ids: list[str] = []
            for start in range(0, count, batch_size):
                actual_ids.extend(staging.get(limit=batch_size, offset=start, include=[])["ids"])
            if count != len(chunks) or len(actual_ids) != count or set(actual_ids) != expected_ids:
                raise ValueError("Replacement vector index does not match stored chunk IDs")
            if chunks:
                # IDs and counts can look correct while the persisted HNSW reader is
                # unusable. Exercise the same query path before publishing the pointer.
                probe = staging.query(
                    query_embeddings=[list(embeddings[0])],
                    n_results=1,
                    include=["distances"],
                )
                probe_ids = probe.get("ids", [[]])
                if not probe_ids or not probe_ids[0] or probe_ids[0][0] not in expected_ids:
                    raise ValueError("Replacement vector index could not answer a probe query")
            commit(staging.name)
        except Exception:
            with suppress(Exception):
                self._client.delete_collection(name=staging.name)
            raise

        # No external calls between the durable commit and the in-memory switch.
        self._collection = staging
        with suppress(Exception):
            self._client.delete_collection(name=old_collection.name)
