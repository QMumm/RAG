import type { Citation, QueryResult, RetrievalDebug, StageCandidate } from './api';

function record(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid response object');
  return value as Record<string, unknown>;
}

function text(value: unknown, nonempty = false): string {
  if (typeof value !== 'string' || (nonempty && !value.trim())) throw new Error('Invalid response text');
  return value;
}

function number(value: unknown, minimum?: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || (minimum !== undefined && value < minimum)) throw new Error('Invalid response number');
  return value;
}

function integer(value: unknown, minimum: number): number {
  const result = number(value, minimum);
  if (!Number.isSafeInteger(result)) throw new Error('Invalid response integer');
  return result;
}

function page(value: unknown): number | null {
  return value == null ? null : integer(value, 1);
}

function score(value: unknown): number | null {
  return value == null ? null : number(value);
}

function items<T>(value: unknown, parse: (item: unknown) => T): T[] {
  if (!Array.isArray(value)) throw new Error('Invalid response array');
  return value.map(parse);
}

function citation(value: unknown): Citation {
  const source = record(value);
  const pageNumber = page(source.page_number);
  const pageEnd = source.page_end === undefined ? undefined : page(source.page_end);
  if (pageEnd != null && (pageNumber === null || pageEnd < pageNumber)) throw new Error('Invalid response page range');
  return {
    chunk_id: text(source.chunk_id, true), document_id: text(source.document_id, true),
    filename: text(source.filename, true), text: text(source.text),
    page_number: pageNumber, score: score(source.score),
    ...(pageEnd === undefined ? {} : { page_end: pageEnd }),
  };
}

function candidate(value: unknown): StageCandidate {
  const item = record(value);
  const result: StageCandidate = {
    rank: integer(item.rank, 1), chunk_id: text(item.chunk_id, true),
    filename: text(item.filename, true), text: text(item.text),
    page_number: page(item.page_number), score: score(item.score),
  };
  if (item.score_label !== undefined) result.score_label = text(item.score_label);
  for (const key of ['bm25_rank', 'vector_rank', 'rrf_rank'] as const) {
    if (item[key] !== undefined) result[key] = item[key] === null ? null : integer(item[key], 1);
  }
  return result;
}

function debug(value: unknown): RetrievalDebug | null {
  if (value == null) return null;
  const payload = record(value);
  const stages = record(payload.stages);
  const timings = record(payload.timings_ms);
  const counts = record(payload.candidate_counts);
  if (typeof payload.rerank_enabled !== 'boolean') throw new Error('Invalid rerank flag');
  const result: RetrievalDebug = {
    stages: {
      bm25: items(stages.bm25, candidate), vector: items(stages.vector, candidate),
      rrf: items(stages.rrf, candidate), rerank: items(stages.rerank, candidate),
    },
    rerank_enabled: payload.rerank_enabled,
    timings_ms: {
      bm25: number(timings.bm25, 0), vector: number(timings.vector, 0),
      rrf: number(timings.rrf, 0), rerank: number(timings.rerank, 0),
      generation: number(timings.generation, 0), total: number(timings.total, 0),
    },
    candidate_counts: {
      bm25: integer(counts.bm25, 0), vector: integer(counts.vector, 0),
      rrf: integer(counts.rrf, 0), rerank: integer(counts.rerank, 0),
      final: integer(counts.final, 0),
    },
  };
  if (timings.query_rewrite != null) result.timings_ms.query_rewrite = number(timings.query_rewrite, 0);
  if (payload.query_context != null) {
    const context = record(payload.query_context);
    result.query_context = {
      retrieval_question: text(context.retrieval_question, true),
      history_turns: integer(context.history_turns, 0),
    };
  }
  return result;
}

/** Validate response fields before they enter React state or streaming callbacks. */
export function parseQueryEvidence(value: unknown): { sources: Citation[]; debug: RetrievalDebug | null } {
  const payload = record(value);
  return { sources: items(payload.sources, citation), debug: debug(payload.debug) };
}

export function parseQueryResult(value: unknown): QueryResult {
  const payload = record(value);
  return { answer: text(payload.answer, true), ...parseQueryEvidence(payload) };
}
