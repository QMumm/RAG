"""Coordinates document ingestion and the end-to-end RAG query pipeline."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Protocol

from .answer_format import clean_answer
from .chunking import chunk_pages
from .config import Settings
from .context import build_context_windows
from .conversation import conversation_answer_question, normalize_history
from .ingestion import DocumentParseError, parse_document
from .model_catalog import list_provider_models
from .model_settings import (
    ModelCatalogRequest,
    ModelSettingsRequest,
    ModelTestRequest,
    apply_model_settings,
    connection_values,
    public_model_settings,
    save_model_settings,
)
from .models import Chunk, Document, DocumentChunkPage
from .observability import record_stage
from .providers import (
    EmbeddingProvider,
    GenerationProvider,
    ProviderError,
    Reranker,
    create_embedder,
    create_generator,
    create_reranker,
    validate_rerank_scores,
)
from .retrieval import BM25Retriever, apply_reranking, reciprocal_rank_fusion
from .storage import VectorIndexError


def _serialized(method):
    """Keep the in-memory BM25 index and persistent stores consistent in one process."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


@dataclass(frozen=True)
class _PreparedQuery:
    """Request-owned evidence and provider captured before releasing the index lock."""

    question: str
    context: str
    generator: GenerationProvider
    sources: list[dict[str, object]]
    debug: dict[str, object] | None
    started: float


class Repository(Protocol):
    def add_document(self, document: Document, chunks: list[Chunk]) -> None: ...
    def list_documents(self) -> list[Document]: ...
    def get_document(self, document_id: str) -> Document | None: ...
    def existing_document_ids(self, document_ids: Sequence[str]) -> set[str]: ...
    def delete_document(self, document_id: str) -> list[Chunk]: ...
    def chunks_for_document(self, document_id: str) -> list[Chunk]: ...
    def document_chunk_page(
        self, document_id: str, page: int, page_size: int, query: str,
    ) -> DocumentChunkPage | None: ...
    def all_chunks(self) -> list[Chunk]: ...
    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]: ...
    def get_index_fingerprint(self) -> str | None: ...
    def set_index_fingerprint(self, fingerprint: str) -> None: ...
    def set_index_state(self, fingerprint: str, collection_name: str) -> None: ...
    def replace_chunks_and_index_state(
        self, chunks: list[Chunk], fingerprint: str, collection_name: str,
    ) -> None: ...
    def is_index_dirty(self) -> bool: ...
    def set_index_dirty(self, dirty: bool) -> None: ...


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    def query(
        self, embedding: list[float], limit: int, *, document_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]: ...
    def delete(self, chunk_ids: list[str]) -> None: ...
    def count(self) -> int: ...
    def matches_chunk_ids(self, chunk_ids: Sequence[str]) -> bool: ...
    def replace(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        commit: Callable[[str], None],
    ) -> None: ...


class IndexRebuildError(RuntimeError):
    """A replacement index could not be committed; the active index is unchanged."""


class IndexMismatchError(RuntimeError):
    """The active index needs rebuilding before it can be used safely."""


class DocumentScopeError(ValueError):
    """The requested document selection is empty or invalid."""


class DocumentScopeNotFoundError(LookupError):
    """At least one selected document no longer exists."""


class EmbeddingValidationError(ProviderError, ValueError):
    """The provider response cannot supply the requested embeddings."""

    def __init__(self, message: str):
        super().__init__(message, category="invalid_response")


class RAGService:
    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        generator: GenerationProvider,
        reranker: Reranker,
    ):
        self.settings = settings
        self.repository = repository
        self.vector_store = vector_store
        self.embedder = embedder
        self.generator = generator
        self.reranker = reranker
        self._lock = RLock()
        self.bm25 = BM25Retriever()
        chunks = repository.all_chunks()
        self.bm25.rebuild(chunks)
        stored_fingerprint = repository.get_index_fingerprint()
        if stored_fingerprint is None and not chunks:
            repository.set_index_fingerprint(embedder.fingerprint)
            stored_fingerprint = embedder.fingerprint
        self.index_mismatch = stored_fingerprint != embedder.fingerprint
        self.index_dirty = repository.is_index_dirty()
        if not vector_store.matches_chunk_ids([chunk.chunk_id for chunk in chunks]):
            # Equal counts do not prove the vectors belong to these chunks.
            # Persist any inconsistency until a verified rebuild repairs it.
            self._set_index_dirty(True)

    def _set_index_dirty(self, dirty: bool) -> None:
        # Stay conservative in memory if persisting or clearing this marker fails.
        if dirty:
            self.index_dirty = True
        self.repository.set_index_dirty(dirty)
        self.index_dirty = dirty

    @_serialized
    def close(self) -> None:
        """Release persistent vector resources owned by this service, when supported."""
        close = getattr(self.vector_store, "close", None)
        if callable(close):
            close()

    @_serialized
    def model_settings(self) -> dict:
        return public_model_settings(
            self.settings, needs_rebuild=self.index_mismatch or self.index_dirty,
        )

    @_serialized
    def update_model_settings(self, request: ModelSettingsRequest) -> dict:
        candidate = apply_model_settings(self.settings, request)
        # Prepare every changed adapter first. Failure leaves both active providers
        # and the on-disk snapshot unchanged.
        def changed(role):
            return connection_values(candidate, role) != connection_values(self.settings, role)

        with record_stage("model_configuration"):
            embedder = create_embedder(candidate) if changed("embedding") else self.embedder
            generator = create_generator(candidate) if changed("generation") else self.generator
            reranker = create_reranker(candidate) if changed("rerank") else self.reranker
            mismatch = self.repository.get_index_fingerprint() != embedder.fingerprint
            save_model_settings(candidate)
            self.settings = candidate
            self.embedder, self.generator, self.reranker = embedder, generator, reranker
            self.index_mismatch = mismatch
        return self.model_settings()

    def test_model_connection(self, request: ModelTestRequest) -> dict:
        # Snapshot configuration under the lock, then probe independently without
        # changing providers, index state or saved settings.
        with self._lock:
            candidate = apply_model_settings(self.settings, request, target=request.target)
        started = perf_counter()
        with record_stage("model_connection_test"):
            if request.target == "embedding":
                vectors = create_embedder(candidate).embed(["RAG connection test"])
                if len(vectors) != 1:
                    raise EmbeddingValidationError("Embedding test requires exactly one vector")
            elif request.target == "generation":
                create_generator(candidate).generate(
                    "Reply with OK.", "This is a connection test. No user documents are included.",
                )
            elif candidate.rerank_provider != "none":
                scores = create_reranker(candidate).score("RAG", ["RAG connection test"])
                validate_rerank_scores(scores, 1)
            else:
                raise ValueError("Reranking is disabled")
        return {
            "status": "ok", "target": request.target,
            "duration_ms": round((perf_counter() - started) * 1000, 2),
        }

    def list_models(self, request: ModelCatalogRequest) -> dict:
        if request.target not in {"generation", "embedding"}:
            raise ValueError("Model catalogs support generation or embedding")
        with self._lock:
            active = {
                role: connection_values(self.settings, role)
                for role in ("generation", "embedding", "rerank")
            }
            # Catalog requests need no selected model. Supply an internal value
            # only for the existing connection validator; no provider is built.
            connection = request.connection.model_copy(update={
                "model": request.connection.model.strip() or active[request.target]["model"],
            })
            candidate_request = ModelSettingsRequest.model_validate({
                **active, request.target: connection,
            })
            candidate = apply_model_settings(
                self.settings, candidate_request, target=request.target,
            )
            values = connection_values(candidate, request.target)
        with record_stage("model_catalog"):
            result = list_provider_models(
                values["provider"], values["base_url"], values["api_key"], request.target,
            )
        return {**result, "target": request.target}

    def _refresh_bm25(self) -> None:
        with record_stage("bm25"):
            self.bm25.rebuild(self.repository.all_chunks())

    def _require_clean_index(self) -> None:
        if self.index_dirty:
            raise IndexMismatchError(
                "Stored chunks and the vector index may be inconsistent. "
                "Rebuild the index with POST /api/v1/index/rebuild."
            )

    def _embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """Bound model requests for both uploads and rebuilds, preserving chunk order."""
        all_vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            with record_stage("embedding"):
                vectors = self.embedder.embed([chunk.text for chunk in batch])
                if len(vectors) != len(batch):
                    raise EmbeddingValidationError(
                        "Embedding provider returned a different number of vectors than requested"
                    )
            all_vectors.extend(vectors)
        return all_vectors

    @_serialized
    def ingest(self, filename: str, content: bytes) -> Document:
        self._require_clean_index()
        if self.index_mismatch:
            raise IndexMismatchError(
                "Embedding configuration changed. Rebuild the index before uploading documents."
            )
        if len(content) > self.settings.max_upload_bytes:
            raise ValueError(f"File exceeds the {self.settings.max_upload_bytes}-byte upload limit")
        with record_stage("parse"):
            pages = parse_document(filename, content)
        with record_stage("chunking"):
            pieces = chunk_pages(
                pages, max_chars=self.settings.chunk_size, overlap=self.settings.chunk_overlap
            )
            if not pieces:
                raise ValueError("No text chunks were created from this file")

        document_id = str(uuid.uuid4())
        safe_name = Path(filename).name.replace("\x00", "") or "upload"
        suffix = Path(safe_name).suffix.lower()
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = self.settings.upload_dir / f"{document_id}{suffix}"
        chunks = [
            Chunk(
                chunk_id=f"{document_id}:{index}", document_id=document_id,
                source=safe_name, text=text, page_number=page,
            )
            for index, (text, page) in enumerate(pieces)
        ]
        vectors = self._embed_chunks(chunks)

        document = Document(
            document_id=document_id,
            filename=safe_name,
            stored_path=str(stored_path),
            size_bytes=len(content),
            chunk_count=len(chunks),
            created_at=datetime.now(UTC).isoformat(),
        )
        self._set_index_dirty(True)
        metadata_attempted = False
        index_attempted = False
        try:
            with record_stage("upload_write"):
                stored_path.write_bytes(content)
            metadata_attempted = True
            with record_stage("metadata_write"):
                self.repository.add_document(document, chunks)
            index_attempted = True
            with record_stage("vector_write"):
                self.vector_store.upsert(chunks, vectors)
            self._refresh_bm25()
            self._set_index_dirty(False)
        except Exception:
            cleanup_failed = False
            if index_attempted:
                try:
                    with record_stage("vector_rollback"):
                        self.vector_store.delete([chunk.chunk_id for chunk in chunks])
                except Exception:
                    cleanup_failed = True
            try:
                with record_stage("upload_rollback"):
                    stored_path.unlink(missing_ok=True)
            except Exception:
                cleanup_failed = True
            if metadata_attempted:
                try:
                    with record_stage("metadata_rollback"):
                        self.repository.delete_document(document_id)
                except Exception:
                    cleanup_failed = True
            try:
                self._refresh_bm25()
            except Exception:
                cleanup_failed = True
            if not cleanup_failed:
                self._set_index_dirty(False)
            raise
        return document

    def list_documents(self) -> list[Document]:
        return self.repository.list_documents()

    @_serialized
    def get_document_chunks(
        self, document_id: str, *, page: int | None = None, page_size: int | None = None,
        query: str | None = None,
    ) -> dict[str, object] | None:
        pagination = {}
        if page is None and page_size is None and query is None:
            document = self.repository.get_document(document_id)
            if document is None:
                return None
            chunks = self.repository.chunks_for_document(document_id)
            indexed_chunks = enumerate(chunks)
            total_chars = sum(len(chunk.text) for chunk in chunks)
        else:
            page_size = page_size or 50
            result = self.repository.document_chunk_page(
                document_id, page or 1, page_size, (query or "").strip(),
            )
            if result is None:
                return None
            document = result.document
            indexed_chunks = result.chunks
            total_chars = result.total_chars
            pagination = {
                "page": result.page, "page_size": page_size, "matched_count": result.matched_count,
                "min_chars": result.min_chars, "max_chars": result.max_chars,
                "max_page": result.max_page,
            }
        return {
            "document_id": document.document_id,
            "filename": document.filename,
            "size_bytes": document.size_bytes,
            "chunk_count": document.chunk_count,
            "total_chars": total_chars,
            "created_at": document.created_at,
            **pagination,
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "index": index,
                    "text": chunk.text,
                    "page_number": chunk.page_number,
                    "char_count": len(chunk.text),
                }
                for index, chunk in indexed_chunks
            ],
        }

    @_serialized
    def delete_document(self, document_id: str) -> bool:
        document = self.repository.get_document(document_id)
        if document is None:
            return False
        chunks = self.repository.chunks_for_document(document_id)
        was_dirty = self.index_dirty
        self._set_index_dirty(True)
        try:
            with record_stage("vector_delete"):
                self.vector_store.delete([chunk.chunk_id for chunk in chunks])
            with record_stage("upload_delete"):
                Path(document.stored_path).unlink(missing_ok=True)
            with record_stage("metadata_delete"):
                self.repository.delete_document(document_id)
        finally:
            self._refresh_bm25()
        if not was_dirty:
            self._set_index_dirty(False)
        return True

    def _reparse_chunks(self) -> list[Chunk]:
        """Prepare fresh chunks from retained uploads without touching the active state."""
        chunks: list[Chunk] = []
        upload_dir = self.settings.upload_dir.resolve()
        for document in self.repository.list_documents():
            try:
                source_path = Path(document.stored_path).resolve()
                if not source_path.is_relative_to(upload_dir):
                    raise OSError("Source is outside the upload directory")
                with source_path.open("rb") as source:
                    content = source.read(self.settings.max_upload_bytes + 1)
            except OSError as exc:
                raise DocumentParseError(
                    "The original upload is unavailable. "
                    "Re-upload the document to refresh its text."
                ) from exc
            if len(content) > self.settings.max_upload_bytes:
                raise DocumentParseError(
                    "The original upload exceeds the configured size limit. "
                    "Reduce its size or increase MAX_UPLOAD_BYTES before refreshing its text."
                )
            with record_stage("parse"):
                pages = parse_document(document.filename, content)
            with record_stage("chunking"):
                pieces = chunk_pages(
                    pages, max_chars=self.settings.chunk_size, overlap=self.settings.chunk_overlap,
                )
                if not pieces:
                    raise DocumentParseError("No text chunks were created from the original upload")
                chunks.extend(
                    Chunk(
                        chunk_id=f"{document.document_id}:{index}",
                        document_id=document.document_id, source=document.filename,
                        text=text, page_number=page,
                    )
                    for index, (text, page) in enumerate(pieces)
                )
        return chunks

    @_serialized
    def rebuild_index(self, *, reparse_documents: bool = False) -> int:
        """Build an isolated replacement and commit its pointer and fingerprint together."""
        chunks = self._reparse_chunks() if reparse_documents else self.repository.all_chunks()
        all_vectors = self._embed_chunks(chunks)
        replacement_bm25 = None
        if reparse_documents:
            # Prepare the lexical snapshot before committing either persistent store.
            replacement_bm25 = BM25Retriever()
            with record_stage("bm25"):
                replacement_bm25.rebuild(chunks)
        else:
            self._refresh_bm25()

        def commit_replacement(name: str) -> None:
            with record_stage("index_commit"):
                if reparse_documents:
                    self.repository.replace_chunks_and_index_state(
                        chunks, self.embedder.fingerprint, name,
                    )
                else:
                    self.repository.set_index_state(self.embedder.fingerprint, name)

        try:
            with record_stage("vector_write"):
                self.vector_store.replace(chunks, all_vectors, commit_replacement)
        except Exception as exc:
            raise IndexRebuildError(
                "Index rebuild could not be committed. The previous index was preserved. "
                "Check local storage and retry POST /api/v1/index/rebuild."
            ) from exc
        self.index_mismatch = False
        self.index_dirty = False
        if replacement_bm25 is not None:
            self.bm25 = replacement_bm25
        return len(chunks)

    @_serialized
    def health(self) -> dict[str, object]:
        rerank_model = (
            f"{self.settings.rerank_provider}:{self.settings.rerank_model}"
            if self.settings.rerank_provider != "none"
            else "none"
        )
        return {
            "status": "needs_rebuild" if self.index_mismatch or self.index_dirty else "ok",
            "documents": len(self.repository.list_documents()),
            "chunks": len(self.bm25.chunks),
            "indexed_vectors": self.vector_store.count(),
            "embedding_model": (
                f"{self.settings.embedding_provider}:{self.settings.effective_embedding_model}"
            ),
            "generation_model": (
                f"{self.settings.generation_provider}:{self.settings.effective_generation_model}"
            ),
            "rerank_model": rerank_model,
        }

    def _finalize_prepared_with_history(
        self,
        prepared: _PreparedQuery | dict[str, object],
        *,
        original_question: str,
        retrieval_question: str,
        turns: tuple,
        generator: GenerationProvider,
        started: float,
        rewrite_ms: float,
    ) -> _PreparedQuery | dict[str, object]:
        debug = prepared.get("debug") if isinstance(prepared, dict) else prepared.debug
        if debug is not None:
            debug["query_context"] = {
                "retrieval_question": retrieval_question, "history_turns": len(turns),
            }
            debug["timings_ms"]["query_rewrite"] = round(rewrite_ms, 2)
            debug["timings_ms"]["total"] = round((perf_counter() - started) * 1000, 2)
        if not isinstance(prepared, dict):
            prepared = replace(
                prepared,
                question=conversation_answer_question(
                    original_question, retrieval_question, turns,
                ),
                generator=generator,
                started=started,
            )
        return prepared

    def _prepare_history_rewrite(
        self,
        question: str,
        *,
        top_k: int | None,
        include_debug: bool,
        document_ids: list[str] | None,
    ) -> tuple[dict[str, object] | None, str, list[str] | None, GenerationProvider | None]:
        """Validate scope and check corpus emptiness before rewriting outside the lock."""
        with self._lock:
            question, document_ids, selected = self._query_scope(question, document_ids)
            if not self.bm25.chunks or (selected is not None and not any(
                chunk.document_id in selected for chunk in self.bm25.chunks
            )):
                empty = self._prepare_query(
                    question, top_k=top_k, include_debug=include_debug,
                    document_ids=document_ids,
                )
                return (
                    empty if isinstance(empty, dict) else None,
                    question, document_ids, None,
                )
            generator = self.generator
        return None, question, document_ids, generator

    def _run_history_rewrite(
        self,
        generator: GenerationProvider,
        question: str,
        turns: tuple,
    ) -> tuple[str, float, float]:
        started = perf_counter()
        with record_stage("query_rewrite"):
            retrieval_question = generator.rewrite_query(question, turns)
            if (
                not isinstance(retrieval_question, str) or not retrieval_question.strip()
                or len(retrieval_question) > 4000
            ):
                raise ProviderError(
                    "Query rewriting returned no usable question", category="invalid_response",
                )
            retrieval_question = retrieval_question.strip()
        rewrite_ms = (perf_counter() - started) * 1000
        return retrieval_question, started, rewrite_ms

    def query(
        self, question: str, *, top_k: int | None = None, include_debug: bool = False,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, object]:
        turns = normalize_history(history)
        retrieval_question = question
        generator = None
        started = 0.0
        rewrite_ms = 0.0
        if turns:
            empty, question, document_ids, generator = self._prepare_history_rewrite(
                question, top_k=top_k, include_debug=include_debug, document_ids=document_ids,
            )
            if empty is not None:
                return empty
            assert generator is not None
            retrieval_question, started, rewrite_ms = self._run_history_rewrite(
                generator, question, turns,
            )
        prepared = self._prepare_query(
            retrieval_question, top_k=top_k, include_debug=include_debug,
            document_ids=document_ids,
        )
        if turns and generator is not None:
            prepared = self._finalize_prepared_with_history(
                prepared,
                original_question=question,
                retrieval_question=retrieval_question,
                turns=turns,
                generator=generator,
                started=started,
                rewrite_ms=rewrite_ms,
            )
        if isinstance(prepared, dict):
            return prepared
        # Generation only consumes this request's captured evidence/provider. A slow
        # or disconnected caller must not keep edited questions or writes waiting.
        stage_started = perf_counter()
        with record_stage("generation"):
            raw_answer = prepared.generator.generate(prepared.question, prepared.context)
            try:
                answer = clean_answer(raw_answer)
            except ValueError as exc:
                raise ProviderError(
                    "Generation response contains no usable answer", category="invalid_response",
                ) from exc
        if prepared.debug is not None:
            prepared.debug["timings_ms"]["generation"] = round(
                (perf_counter() - stage_started) * 1000, 2,
            )
            prepared.debug["timings_ms"]["total"] = round(
                (perf_counter() - prepared.started) * 1000, 2,
            )
        return {"answer": answer, "sources": prepared.sources, "debug": prepared.debug}

    def query_stream(
        self, question: str, *, top_k: int | None = None, include_debug: bool = False,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[dict[str, object]]:
        """Stream retrieval stages, retrieved evidence, answer deltas, and final result."""
        turns = normalize_history(history)
        retrieval_question = question
        generator = None
        started = 0.0
        rewrite_ms = 0.0
        if turns:
            empty, question, document_ids, generator = self._prepare_history_rewrite(
                question, top_k=top_k, include_debug=include_debug, document_ids=document_ids,
            )
            if empty is not None:
                yield {"type": "done", **empty}
                return
            assert generator is not None
            yield {"type": "stage", "stage": "rewriting"}
            retrieval_question, started, rewrite_ms = self._run_history_rewrite(
                generator, question, turns,
            )

        yield {"type": "stage", "stage": "retrieving"}
        prepared = self._prepare_query(
            retrieval_question, top_k=top_k, include_debug=include_debug,
            document_ids=document_ids,
        )
        if turns and generator is not None:
            prepared = self._finalize_prepared_with_history(
                prepared,
                original_question=question,
                retrieval_question=retrieval_question,
                turns=turns,
                generator=generator,
                started=started,
                rewrite_ms=rewrite_ms,
            )
        if isinstance(prepared, dict):
            yield {"type": "done", **prepared}
            return

        yield {
            "type": "evidence",
            "sources": prepared.sources,
            "debug": prepared.debug,
        }
        yield {"type": "stage", "stage": "generating"}

        stage_started = perf_counter()
        chunks: list[str] = []
        suppress_deltas = False
        pending_delta = ""
        control_prefix = "<decision"
        with record_stage("generation"):
            stream_fn = getattr(prepared.generator, "generate_stream", None)
            if callable(stream_fn):
                upstream = stream_fn(prepared.question, prepared.context)
                try:
                    for delta in upstream:
                        if not isinstance(delta, str) or not delta:
                            continue
                        chunks.append(delta)
                        if suppress_deltas:
                            continue
                        pending_delta += delta
                        # Keep a possible control prefix until the next delta resolves it.
                        # Once a control starts, final cleanup handles the remaining answer.
                        opening = re.search(control_prefix, pending_delta, re.IGNORECASE)
                        if opening:
                            visible_delta = pending_delta[:opening.start()]
                            pending_delta = ""
                            suppress_deltas = True
                        else:
                            keep = next((
                                size for size in range(len(control_prefix) - 1, 0, -1)
                                if pending_delta[-size:].lower() == control_prefix[:size]
                            ), 0)
                            boundary = len(pending_delta) - keep
                            visible_delta, pending_delta = (
                                pending_delta[:boundary], pending_delta[boundary:],
                            )
                        if visible_delta:
                            yield {"type": "delta", "text": visible_delta}
                finally:
                    close = getattr(upstream, "close", None)
                    if callable(close):
                        close()
                if pending_delta:
                    yield {"type": "delta", "text": pending_delta}
                raw_answer = "".join(chunks)
            else:
                raw_answer = prepared.generator.generate(prepared.question, prepared.context)
            try:
                answer = clean_answer(raw_answer)
            except ValueError as exc:
                raise ProviderError(
                    "Generation response contains no usable answer", category="invalid_response",
                ) from exc
        if prepared.debug is not None:
            prepared.debug["timings_ms"]["generation"] = round(
                (perf_counter() - stage_started) * 1000, 2,
            )
            prepared.debug["timings_ms"]["total"] = round(
                (perf_counter() - prepared.started) * 1000, 2,
            )
        yield {
            "type": "done",
            "answer": answer,
            "sources": prepared.sources,
            "debug": prepared.debug,
        }

    def _query_scope(
        self, question: str, document_ids: list[str] | None,
    ) -> tuple[str, list[str] | None, set[str] | None]:
        """Validate under the index lock, again after any slow query rewrite."""
        self._require_clean_index()
        if self.index_mismatch:
            raise IndexMismatchError(
                "Embedding configuration changed. "
                "Rebuild the index with POST /api/v1/index/rebuild."
            )
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        if len(question) > 4000:
            raise ValueError("Question must contain 1 to 4000 characters")
        selected_ids: list[str] | None = None
        selected: set[str] | None = None
        if document_ids is not None:
            if not isinstance(document_ids, list) or not 1 <= len(document_ids) <= 100:
                raise DocumentScopeError("Select between 1 and 100 document identifiers")
            if any(
                not isinstance(value, str) or not value.strip() or len(value.strip()) > 128
                for value in document_ids
            ):
                raise DocumentScopeError("Document identifiers must contain 1 to 128 characters")
            selected_ids = list(dict.fromkeys(value.strip() for value in document_ids))
            selected = set(selected_ids)
            if not selected.issubset(self.repository.existing_document_ids(selected_ids)):
                raise DocumentScopeNotFoundError("One or more selected documents no longer exist")
        return question, selected_ids, selected

    @_serialized
    def _prepare_query(
        self, question: str, *, top_k: int | None = None, include_debug: bool = False,
        document_ids: list[str] | None = None,
    ) -> _PreparedQuery | dict[str, object]:
        question, selected_ids, selected = self._query_scope(question, document_ids)
        # Mutations refresh this snapshot while holding the same service lock.
        chunks = self.bm25.chunks
        if not chunks or (selected is not None and not any(
            chunk.document_id in selected for chunk in chunks
        )):
            return {
                "answer": "当前知识库中没有找到相关资料。",
                "sources": [],
                "debug": (
                    {
                        "stages": {"bm25": [], "vector": [], "rrf": [], "rerank": []},
                        "rerank_enabled": self.settings.rerank_provider != "none",
                        "timings_ms": {
                            "bm25": 0.0, "vector": 0.0, "rrf": 0.0,
                            "rerank": 0.0, "generation": 0.0, "total": 0.0,
                        },
                        "candidate_counts": {
                            "bm25": 0, "vector": 0, "rrf": 0, "rerank": 0, "final": 0,
                        },
                    }
                    if include_debug
                    else None
                ),
            }
        top_k = top_k or self.settings.default_top_k
        candidates = self.settings.retrieval_candidates
        timings: dict[str, float] = {}
        started = perf_counter()
        stage_started = perf_counter()
        with record_stage("bm25"):
            bm25_results = (
                self.bm25.search(question, candidates, document_ids=selected)
                if selected is not None else self.bm25.search(question, candidates)
            )
        timings["bm25"] = (perf_counter() - stage_started) * 1000
        stage_started = perf_counter()
        with record_stage("embedding"):
            query_vectors = self.embedder.embed([question])
            if len(query_vectors) != 1:
                raise EmbeddingValidationError(
                    "Embedding provider did not return exactly one query vector"
                )
        with record_stage("vector_search"):
            try:
                vector_results = (
                    self.vector_store.query(query_vectors[0], candidates, document_ids=selected_ids)
                    if selected_ids is not None
                    else self.vector_store.query(query_vectors[0], candidates)
                )
            except VectorIndexError as exc:
                self._set_index_dirty(True)
                raise IndexMismatchError(
                    "The vector index could not be queried. "
                    "Rebuild the index with POST /api/v1/index/rebuild."
                ) from exc
        timings["vector"] = (perf_counter() - stage_started) * 1000
        stage_started = perf_counter()
        ids = [chunk.chunk_id for chunk, _ in bm25_results] + [
            chunk_id for chunk_id, _ in vector_results
        ]
        with record_stage("metadata_read"):
            chunks_by_id = self.repository.get_chunks(ids)
            if any(chunk_id not in chunks_by_id for chunk_id in ids):
                self._set_index_dirty(True)
                raise IndexMismatchError(
                    "Stored chunks and the vector index are inconsistent. "
                    "Rebuild the index with POST /api/v1/index/rebuild."
                )
            if selected is not None:
                # Keep metadata authoritative even if an adapter returns an out-of-scope ID.
                chunks_by_id = {
                    chunk_id: chunk for chunk_id, chunk in chunks_by_id.items()
                    if chunk.document_id in selected
                }
                bm25_results = [
                    (chunks_by_id[chunk.chunk_id], score) for chunk, score in bm25_results
                    if chunk.chunk_id in chunks_by_id
                ]
                vector_results = [
                    (chunk_id, distance) for chunk_id, distance in vector_results
                    if chunk_id in chunks_by_id
                ]
        with record_stage("rrf"):
            fused = reciprocal_rank_fusion(
                bm25_results, vector_results, chunks_by_id, rrf_k=self.settings.rrf_k
            )
        timings["rrf"] = (perf_counter() - stage_started) * 1000
        rerank_enabled = self.settings.rerank_provider != "none"
        stage_started = perf_counter()
        reranked = []
        if rerank_enabled:
            with record_stage("rerank"):
                reranked = apply_reranking(question, fused[:candidates], self.reranker, candidates)
        timings["rerank"] = (perf_counter() - stage_started) * 1000
        ranked = reranked[:top_k] if rerank_enabled else fused[:top_k]
        windows = build_context_windows(ranked, chunks, document_ids=selected)
        if not windows:
            return {
                "answer": (
                    "当前检索片段超出上下文预算，请减小文本块长度后重新解析资料。"
                    if ranked else "当前知识库中没有找到相关资料。"
                ),
                "sources": [],
                "debug": self._debug_payload(
                    include_debug=include_debug,
                    rerank_enabled=rerank_enabled,
                    bm25_results=bm25_results,
                    vector_results=vector_results,
                    fused=fused,
                    reranked=reranked,
                    chunks_by_id=chunks_by_id,
                    timings=timings,
                    started=started,
                    final_count=0,
                ),
            }
        context = "\n\n".join(
            f"[来源 {index}: {window.anchor.source}]\n{window.text}"
            for index, window in enumerate(windows, start=1)
        )
        sources = [
            {
                "chunk_id": window.anchor.chunk_id,
                "chunk_ids": list(window.chunk_ids),
                "document_id": window.anchor.document_id,
                "filename": window.anchor.source,
                "page_number": window.page_number,
                "page_end": window.page_end,
                "text": window.text,
                "score": (
                    window.anchor.rerank_score if rerank_enabled else window.anchor.rank_score
                ),
            }
            for window in windows
        ]
        debug = self._debug_payload(
            include_debug=include_debug,
            rerank_enabled=rerank_enabled,
            bm25_results=bm25_results,
            vector_results=vector_results,
            fused=fused,
            reranked=reranked,
            chunks_by_id=chunks_by_id,
            timings=timings,
            started=started,
            final_count=len(windows),
        )
        return _PreparedQuery(question, context, self.generator, sources, debug, started)

    @staticmethod
    def _debug_payload(
        *,
        include_debug: bool,
        rerank_enabled: bool,
        bm25_results: list[tuple[Chunk, float]],
        vector_results: list[tuple[str, float]],
        fused: list[Chunk],
        reranked: list[Chunk],
        chunks_by_id: dict[str, Chunk],
        timings: dict[str, float],
        started: float,
        final_count: int,
    ) -> dict[str, object] | None:
        if not include_debug:
            return None

        def candidate(
            chunk: Chunk,
            rank: int,
            score: float | None,
            score_label: str,
            *,
            include_provenance: bool = False,
            rrf_rank: int | None = None,
        ) -> dict[str, object]:
            item: dict[str, object] = {
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "filename": chunk.source,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "score": score,
                "score_label": score_label,
            }
            if include_provenance:
                item["bm25_rank"] = chunk.bm25_rank
                item["vector_rank"] = chunk.vector_rank
            if rrf_rank is not None:
                item["rrf_rank"] = rrf_rank
            return item

        bm25 = [
            candidate(chunk, rank, float(score), "BM25")
            for rank, (chunk, score) in enumerate(bm25_results, start=1)
        ]
        # Chroma returns cosine distance: smaller values indicate closer vectors.
        vector = [
            candidate(
                chunks_by_id[chunk_id], rank, float(distance), "cosine distance (lower is better)",
            )
            for rank, (chunk_id, distance) in enumerate(vector_results, start=1)
            if chunk_id in chunks_by_id
        ]
        rrf_ranks = {chunk.chunk_id: rank for rank, chunk in enumerate(fused, start=1)}
        rrf = [
            candidate(
                chunk, rank, float(chunk.rank_score or 0.0), "RRF",
                include_provenance=True,
            )
            for rank, chunk in enumerate(fused, start=1)
        ]
        rerank = [
            candidate(
                chunk, rank, float(chunk.rerank_score or 0.0), "reranker",
                include_provenance=True,
                rrf_rank=rrf_ranks.get(chunk.chunk_id),
            )
            for rank, chunk in enumerate(reranked, start=1)
        ] if rerank_enabled else []
        timings = {
            "bm25": round(timings.get("bm25", 0.0), 2),
            "vector": round(timings.get("vector", 0.0), 2),
            "rrf": round(timings.get("rrf", 0.0), 2),
            "rerank": round(timings.get("rerank", 0.0), 2),
            "generation": round(timings.get("generation", 0.0), 2),
            "total": round((perf_counter() - started) * 1000, 2),
        }
        return {
            "stages": {"bm25": bm25, "vector": vector, "rrf": rrf, "rerank": rerank},
            "rerank_enabled": rerank_enabled,
            "timings_ms": timings,
            "candidate_counts": {
                "bm25": len(bm25),
                "vector": len(vector),
                "rrf": len(rrf),
                "rerank": len(rerank),
                "final": final_count,
            },
        }
