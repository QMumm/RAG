import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, registerQueryStream } from './api';

afterEach(() => vi.restoreAllMocks());

function jsonResponse(payload: unknown) {
  return new Response(JSON.stringify(payload), {
    headers: { 'Content-Type': 'application/json', 'X-Request-ID': 'response-validation' },
  });
}

function sseResponse(events: unknown[]) {
  return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), {
    headers: { 'Content-Type': 'text/event-stream', 'X-Request-ID': 'response-validation' },
  });
}

const source = {
  chunk_id: 'chunk-1', document_id: 'doc-1', filename: 'lesson.txt',
  page_number: null, text: 'retrieval evidence', score: null,
};

function retrievalDebug() {
  return {
    stages: {
      bm25: [{ rank: 1, chunk_id: 'chunk-1', filename: 'lesson.txt', text: 'evidence', page_number: null, score: -0.2 }],
      vector: [], rrf: [], rerank: [],
    },
    rerank_enabled: false,
    timings_ms: { bm25: 1, vector: 2, rrf: 1, rerank: 0, generation: 3, total: 7 },
    candidate_counts: { bm25: 1, vector: 0, rrf: 0, rerank: 0, final: 1 },
  };
}

describe('response boundary regressions', () => {
  it.each([
    ['null citation', { answer: 'answer', sources: [null] }],
    ['nonnumeric citation score', { answer: 'answer', sources: [{ ...source, score: '0.5' }] }],
    ['invalid retrieval debug', { answer: 'answer', sources: [source], debug: {} }],
  ])('rejects a %s before a JSON answer reaches React', async (_name, payload) => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse(payload));
    await expect(api.query('question')).rejects.toMatchObject({
      code: 'HTTP_ERROR', requestId: 'response-validation',
    });
  });

  it.each([
    ['null citation', { type: 'done', answer: 'answer', sources: [null] }],
    ['invalid retrieval debug', { type: 'done', answer: 'answer', sources: [source], debug: {} }],
  ])('rejects a %s before a final SSE answer reaches React', async (_name, payload) => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(sseResponse([payload]));
    await expect(api.query('question')).rejects.toMatchObject({
      code: 'HTTP_ERROR', requestId: 'response-validation',
    });
  });

  it('does not publish malformed evidence to a live React callback', async () => {
    const controller = new AbortController();
    const onEvidence = vi.fn();
    registerQueryStream(controller.signal, { onEvidence });
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(sseResponse([
      { type: 'evidence', sources: [source], debug: {} },
      { type: 'done', answer: 'answer', sources: [source] },
    ]));
    await expect(api.query('question', undefined, controller.signal)).rejects.toMatchObject({
      code: 'HTTP_ERROR', requestId: 'response-validation',
    });
    expect(onEvidence).not.toHaveBeenCalled();
  });

  it('keeps a valid answer with optional debug and page information omitted', async () => {
    const sourceWithoutPage = { chunk_id: 'chunk-1', document_id: 'doc-1', filename: 'lesson.txt', text: 'retrieval evidence' };
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ answer: 'answer', sources: [sourceWithoutPage] }));
    await expect(api.query('question')).resolves.toMatchObject({ answer: 'answer', sources: [source] });
  });

  it.each([
    ['candidate text', (debug: ReturnType<typeof retrievalDebug>) => { Object.assign(debug.stages.bm25[0], { text: {} }); }],
    ['candidate score label', (debug: ReturnType<typeof retrievalDebug>) => { Object.assign(debug.stages.bm25[0], { score_label: {} }); }],
    ['timing', (debug: ReturnType<typeof retrievalDebug>) => { Object.assign(debug.timings_ms, { total: '7' }); }],
  ])('rejects invalid nested %s used by the inspector', async (_name, corrupt) => {
    const debug = retrievalDebug();
    corrupt(debug);
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(sseResponse([
      { type: 'done', answer: 'answer', sources: [source], debug },
    ]));
    await expect(api.query('question')).rejects.toMatchObject({
      code: 'HTTP_ERROR', requestId: 'response-validation',
    });
  });

  it('preserves negative BM25 scores and accepts missing optional stage metadata', async () => {
    const debug = retrievalDebug();
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(sseResponse([
      { type: 'done', answer: 'answer', sources: [source], debug },
    ]));
    await expect(api.query('question')).resolves.toMatchObject({ debug });
  });

  it('keeps full debug, page ranges, rank provenance and query rewrite metadata', async () => {
    const base = retrievalDebug();
    const sourceWithPage = { ...source, page_number: 2, page_end: 4, score: 0.8 };
    const debug = {
      ...base,
      query_context: { retrieval_question: 'standalone retrieval question', history_turns: 2 },
      timings_ms: { ...base.timings_ms, query_rewrite: 1.5 },
      stages: {
        ...base.stages,
        bm25: [{ ...base.stages.bm25[0], score_label: 'BM25', bm25_rank: 1, vector_rank: null, rrf_rank: 1 }],
      },
    };
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(sseResponse([
      { type: 'done', answer: 'answer', sources: [sourceWithPage], debug },
    ]));
    await expect(api.query('question')).resolves.toEqual({ answer: 'answer', sources: [sourceWithPage], debug });
  });

  it('preserves cancellation after a JSON response finishes decoding', async () => {
    const controller = new AbortController();
    const response = jsonResponse({ answer: 'answer', sources: [] });
    vi.spyOn(response, 'json').mockImplementation(async () => {
      controller.abort();
      return { answer: 'answer', sources: [] };
    });
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(response);
    await expect(api.query('question', undefined, controller.signal)).rejects.toMatchObject({ name: 'AbortError' });
  });

  it('honors cancellation triggered by an earlier event in the same network chunk', async () => {
    const controller = new AbortController();
    registerQueryStream(controller.signal, { onDelta: () => controller.abort() });
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(sseResponse([
      { type: 'delta', text: 'partial answer' },
      { type: 'done', answer: 'completed answer', sources: [] },
    ]));
    await expect(api.query('question', undefined, controller.signal)).rejects.toMatchObject({
      name: 'AbortError',
    });
  });
});
