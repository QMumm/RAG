"""Model adapters. The rest of the application depends only on these small interfaces."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from numbers import Real
from typing import Protocol

import httpx

from .answer_format import ANSWER_INSTRUCTIONS, answer_user_content
from .config import Settings
from .conversation import (
    REWRITE_INSTRUCTIONS,
    ConversationTurn,
    parse_rewritten_question,
    rewrite_user_content,
)


class EmbeddingProvider(Protocol):
    fingerprint: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class GenerationProvider(Protocol):
    def generate(self, question: str, context: str) -> str: ...
    def rewrite_query(self, question: str, history: Sequence[ConversationTurn]) -> str: ...


class Reranker(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class ProviderError(RuntimeError):
    CATEGORIES = frozenset({
        "timeout", "connection", "authentication", "rate_limit", "upstream",
        "invalid_response", "provider_error",
    })
    ERROR_CODES = CATEGORIES | {
        "model_not_found", "endpoint_not_supported", "request_rejected", "client_restricted",
    }

    def __init__(
        self, message: str, *, category: str = "provider_error",
        error_code: str | None = None, upstream_status: int | None = None,
    ):
        super().__init__(message)
        self.category = category if category in self.CATEGORIES else "provider_error"
        self.error_code = (
            error_code if isinstance(error_code, str) and error_code in self.ERROR_CODES
            else self.category
        )
        self.upstream_status = (
            upstream_status
            if type(upstream_status) is int and 300 <= upstream_status <= 599
            else None
        )


_RESPONSE_ERRORS = (
    httpx.HTTPError, KeyError, ValueError, IndexError, TypeError, AttributeError, OverflowError,
)


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _sse_data(lines: Iterator[str]) -> Iterator[str]:
    """Read complete SSE events; a single JSON payload may span multiple data lines."""
    data: list[str] = []
    for line in lines:
        if line == "":
            if data:
                yield "\n".join(data)
                data = []
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
    # An event without its terminating blank line is incomplete, even at EOF.


def _http_failure_code(response: httpx.Response, category: str) -> str:
    """Classify known metadata; never return upstream text or arbitrary error codes."""
    try:
        payload = response.json()
    except ValueError:
        # Some gateways append SSE diagnostics after the initial JSON error.
        # Parse only the first object and keep every returned value allowlisted.
        try:
            payload, _ = json.JSONDecoder().raw_decode(response.text.lstrip())
        except ValueError:
            payload = None
    error = payload.get("error", payload) if isinstance(payload, dict) else None
    if (
        response.status_code == 403 and isinstance(error, dict)
        and error.get("message") == "This account only allows Codex official clients"
    ):
        return "client_restricted"
    if category in {"authentication", "rate_limit"}:
        return category
    if isinstance(error, dict):
        codes = (error.get("code"), error.get("type"))
        if any(isinstance(code, str) and code in {
            "model_not_found", "model_not_available", "invalid_model", "unknown_model",
            "unsupported_model", "model_not_supported",
        } for code in codes):
            return "model_not_found"
        if any(isinstance(code, str) and code in {
            "endpoint_not_found", "unsupported_endpoint", "unsupported_api",
            "method_not_allowed", "unsupported_operation",
        } for code in codes):
            return "endpoint_not_supported"
    if response.status_code in {404, 405, 501}:
        return "endpoint_not_supported"
    if 400 <= response.status_code < 500:
        return "request_rejected"
    return category


def _provider_failure(message: str, cause: Exception) -> ProviderError:
    error_code = None
    upstream_status = None
    if isinstance(cause, httpx.TimeoutException):
        category = "timeout"
    elif isinstance(cause, httpx.HTTPStatusError):
        status = cause.response.status_code
        category = (
            "authentication" if status in {401, 403}
            else "rate_limit" if status == 429
            else "upstream"
        )
        error_code = _http_failure_code(cause.response, category)
        upstream_status = status
    elif isinstance(cause, httpx.RequestError):
        category = "connection"
    elif isinstance(cause, httpx.HTTPError):
        category = "upstream"
    elif isinstance(
        cause, (KeyError, ValueError, IndexError, TypeError, AttributeError, OverflowError)
    ):
        category = "invalid_response"
    else:
        category = "provider_error"
    return ProviderError(
        f"{message}: {cause}", category=category,
        error_code=error_code, upstream_status=upstream_status,
    )


def _validate_embeddings(vectors, count: int, mismatch_message: str) -> list[list[float]]:
    if not isinstance(vectors, list):
        raise ValueError("Embedding response must contain a list of vectors")
    if len(vectors) != count:
        raise ProviderError(mismatch_message, category="invalid_response")
    dimension = None
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise ValueError("Embedding response must contain nonempty vector lists")
        if dimension is None:
            dimension = len(vector)
        if len(vector) != dimension:
            raise ValueError("Embedding response vectors must have the same dimension")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Embedding response values must be finite numbers")
    return vectors


def _generation_text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Generation response must contain nonempty text")
    return value.strip()


def validate_rerank_scores(scores, count: int) -> list[float]:
    """Require one finite numeric score per candidate before ranking or serialization."""
    try:
        if len(scores) != count:
            raise ValueError("Reranker returned a different number of scores than requested")
        validated: list[float] = []
        for score in scores:
            if isinstance(score, bool) or not isinstance(score, Real):
                raise ValueError("Reranker scores must be finite numbers")
            value = float(score)
            if not math.isfinite(value):
                raise ValueError("Reranker scores must be finite numbers")
            validated.append(value)
        return validated
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProviderError(
            "Reranker returned invalid scores", category="invalid_response"
        ) from exc


class OllamaEmbeddings:
    def __init__(self, base_url: str, model: str, api_key: str = ""):
        self.base_url, self.model = base_url, model
        self.api_key = api_key
        self.fingerprint = f"ollama:{base_url}:{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = httpx.post(
                f"{self.base_url}/api/embed",
                headers=_auth_headers(self.api_key),
                json={"model": self.model, "input": list(texts)}, timeout=120,
            )
            response.raise_for_status()
            vectors = response.json()["embeddings"]
            return _validate_embeddings(
                vectors, len(texts),
                "Ollama returned a different number of embeddings than requested",
            )
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure(f"Ollama embeddings failed ({self.model})", exc) from exc


class OpenAIEmbeddings:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model
        self.fingerprint = f"openai:{base_url}:{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = httpx.post(
                f"{self.base_url}/embeddings",
                headers=_auth_headers(self.api_key),
                json={"model": self.model, "input": list(texts)},
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()["data"]
            if not isinstance(data, list) or any(
                not isinstance(item, dict) or type(item.get("index")) is not int
                for item in data
            ):
                raise ValueError("Embedding response must contain objects with integer indices")
            data = sorted(data, key=lambda item: item["index"])
            if [item["index"] for item in data] != list(range(len(texts))):
                raise ValueError("Embedding response indices do not match the inputs")
            vectors = [item["embedding"] for item in data]
            return _validate_embeddings(
                vectors, len(texts),
                "OpenAI-compatible API returned a different number of embeddings",
            )
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure(f"Embedding API failed ({self.model})", exc) from exc


class _GenerationTasks:
    """Keep answer generation and query rewriting distinct across wire protocols."""

    def _complete(self, system: str, user: str) -> str:
        raise NotImplementedError

    def _complete_stream(self, system: str, user: str) -> Iterator[str]:
        yield self._complete(system, user)

    def generate(self, question: str, context: str) -> str:
        return self._complete(ANSWER_INSTRUCTIONS, answer_user_content(question, context))

    def generate_stream(self, question: str, context: str) -> Iterator[str]:
        yield from self._complete_stream(
            ANSWER_INSTRUCTIONS, answer_user_content(question, context),
        )

    def rewrite_query(self, question: str, history: Sequence[ConversationTurn]) -> str:
        raw = self._complete(REWRITE_INSTRUCTIONS, rewrite_user_content(question, history))
        try:
            return parse_rewritten_question(raw)
        except ValueError as exc:
            raise ProviderError(
                "Query rewriting returned no usable standalone question",
                category="invalid_response",
            ) from exc


class OllamaGenerator(_GenerationTasks):
    def __init__(self, base_url: str, model: str, api_key: str = ""):
        self.base_url, self.model = base_url, model
        self.api_key = api_key

    def _complete(self, system: str, user: str) -> str:
        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                headers=_auth_headers(self.api_key),
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                },
                timeout=180,
            )
            response.raise_for_status()
            payload = response.json()
            # Some compatible services omit completion metadata. An explicit
            # status must still describe a finished answer, never a partial one.
            if (
                ("done" in payload and payload["done"] is not True)
                or ("done_reason" in payload and payload["done_reason"] != "stop")
            ):
                raise ValueError("Ollama generation did not complete")
            return _generation_text(payload["message"]["content"])
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure(f"Ollama generation failed ({self.model})", exc) from exc

    def _complete_stream(self, system: str, user: str) -> Iterator[str]:
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/api/chat",
                headers=_auth_headers(self.api_key),
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": True,
                },
                timeout=180,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    response.raise_for_status()
                saw_text = False
                completed = False
                for line in response.iter_lines():
                    raw = line.strip()
                    if not raw:
                        continue
                    payload = json.loads(raw)
                    if not isinstance(payload, dict):
                        raise ValueError("Ollama stream chunk must be a JSON object")
                    if payload.get("error") is not None:
                        raise ValueError("Ollama generation did not complete")
                    message = payload.get("message")
                    if isinstance(message, dict):
                        delta = message.get("content")
                        if isinstance(delta, str) and delta:
                            if delta.strip():
                                saw_text = True
                            yield delta
                    if payload.get("done") is True:
                        if "done_reason" in payload and payload["done_reason"] != "stop":
                            raise ValueError("Ollama generation did not complete")
                        completed = True
                        break
                if not saw_text or not completed:
                    raise ValueError("Ollama generation did not complete")
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure(f"Ollama generation failed ({self.model})", exc) from exc


class OpenAIGenerator(_GenerationTasks):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def _complete(self, system: str, user: str) -> str:
        messages = [
            {
                "role": "system",
                "content": system,
            },
            {"role": "user", "content": user},
        ]
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=_auth_headers(self.api_key),
                json={"model": self.model, "messages": messages, "temperature": 0.1},
                timeout=180,
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if "finish_reason" in choice and choice["finish_reason"] != "stop":
                raise ValueError("Chat completion did not finish with a text answer")
            return _generation_text(choice["message"]["content"])
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure(f"Generation API failed ({self.model})", exc) from exc

    def _complete_stream(self, system: str, user: str) -> Iterator[str]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=_auth_headers(self.api_key),
                json={
                    "model": self.model, "messages": messages,
                    "temperature": 0.1, "stream": True,
                },
                timeout=180,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    response.raise_for_status()
                saw_text = False
                completed = False
                saw_done = False
                for data in _sse_data(response.iter_lines()):
                    if data == "[DONE]":
                        saw_done = True
                        break
                    payload = json.loads(data)
                    if not isinstance(payload, dict):
                        raise ValueError("Chat stream chunk must be a JSON object")
                    if payload.get("error") is not None:
                        raise ValueError("Chat completion did not finish with a text answer")
                    choices = payload.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason")
                    if finish_reason is not None and finish_reason != "stop":
                        raise ValueError("Chat completion did not finish with a text answer")
                    if finish_reason == "stop":
                        completed = True
                    delta = (choice.get("delta") or {}).get("content")
                    if isinstance(delta, str) and delta:
                        if delta.strip():
                            saw_text = True
                        yield delta
                if not saw_text or not completed or not saw_done:
                    raise ValueError("Chat completion did not finish with a text answer")
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure(f"Generation API failed ({self.model})", exc) from exc


class NoOpReranker:
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [0.0] * len(documents)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ProviderError(
                "CrossEncoder requires the optional dependency. "
                "Install with: pip install -e .[local-reranker]"
            ) from exc
        try:
            self.model = CrossEncoder(model_name)
        except Exception as exc:
            raise ProviderError("CrossEncoder model could not be loaded") from exc

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        try:
            scores = self.model.predict([(query, text) for text in documents])
        except Exception as exc:
            raise ProviderError("CrossEncoder reranking failed") from exc
        return validate_rerank_scores(scores, len(documents))


class CohereReranker:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        try:
            response = httpx.post(
                f"{self.base_url}/rerank",
                headers={
                    "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                },
                json={
                    "model": self.model, "query": query,
                    "documents": list(documents), "top_n": len(documents),
                },
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()["results"]
            if not isinstance(result, list) or len(result) != len(documents):
                raise ValueError("Rerank response must contain one score for each document")
            scores = [0.0] * len(documents)
            seen_indices = set()
            for row in result:
                index = row["index"]
                score = row["relevance_score"]
                if (
                    isinstance(index, bool) or not isinstance(index, int)
                    or not 0 <= index < len(documents) or index in seen_indices
                ):
                    raise ValueError("Rerank response contains invalid document indices")
                if (
                    isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                ):
                    raise ValueError("Rerank response scores must be finite numbers")
                scores[index] = float(score)
                seen_indices.add(index)
            return scores
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure(f"Cohere reranking failed ({self.model})", exc) from exc


def create_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "fastembed":
        from .local_embeddings import FastEmbedEmbeddings

        return FastEmbedEmbeddings(settings.effective_embedding_model)
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddings(
            settings.embedding_endpoint, settings.effective_embedding_model, settings.embedding_key
        )
    return OpenAIEmbeddings(
        settings.embedding_endpoint, settings.embedding_key, settings.effective_embedding_model
    )


def create_generator(settings: Settings) -> GenerationProvider:
    if settings.generation_provider == "ollama":
        return OllamaGenerator(
            settings.generation_endpoint, settings.effective_generation_model,
            settings.generation_key,
        )
    if settings.generation_provider == "openai":
        return OpenAIGenerator(
            settings.generation_endpoint, settings.generation_key,
            settings.effective_generation_model,
        )
    if settings.generation_provider in {"openai_responses", "anthropic", "gemini"}:
        from .native_generation import (
            AnthropicGenerator,
            GeminiGenerator,
            OpenAIResponsesGenerator,
        )

        adapter = {
            "openai_responses": OpenAIResponsesGenerator,
            "anthropic": AnthropicGenerator,
            "gemini": GeminiGenerator,
        }[settings.generation_provider]
        return adapter(
            settings.generation_endpoint, settings.generation_key,
            settings.effective_generation_model,
        )
    raise ValueError("Unsupported generation provider")


def create_reranker(settings: Settings) -> Reranker:
    if settings.rerank_provider == "cross_encoder":
        return CrossEncoderReranker(settings.rerank_model)
    if settings.rerank_provider == "cohere":
        return CohereReranker(
            settings.cohere_base_url, settings.cohere_api_key, settings.rerank_model
        )
    return NoOpReranker()


def create_providers(settings: Settings) -> tuple[EmbeddingProvider, GenerationProvider, Reranker]:
    return create_embedder(settings), create_generator(settings), create_reranker(settings)
