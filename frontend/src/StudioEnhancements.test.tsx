import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, type ModelConfiguration } from './api';
import { DocumentChunksModal } from './DocumentChunksModal';
import { ModelSettings } from './ModelSettings';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  window.localStorage.clear();
  delete document.documentElement.dataset.theme;
});

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function sseResponse(events: Record<string, unknown>[]) {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const event of events) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
      }
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8', 'X-Request-ID': 'stream-req-1' },
  });
}

describe('RAG Studio enhancements', () => {
  it('keeps an active document filter accessible after deleting down to three documents', async () => {
    let documents = Array.from({ length: 4 }, (_, index) => ({
      document_id: `doc-${index}`, filename: `lesson-${index}.md`,
      size_bytes: 100, chunk_count: 1, created_at: '2026-12-08T00:00:00Z',
    }));
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === '/health') return jsonResponse({ status: 'ok', documents: documents.length, chunks: documents.length, indexed_vectors: documents.length, embedding_model: 'ollama:bge-m3' });
      if (url === '/api/v1/documents') return jsonResponse(documents);
      if (url === '/api/v1/documents/doc-0' && init?.method === 'DELETE') {
        documents = documents.filter((doc) => doc.document_id !== 'doc-0');
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    render(<App />);
    const filter = await screen.findByRole('searchbox', { name: '筛选知识库资料' });
    await userEvent.type(filter, 'lesson-0');
    await userEvent.click(screen.getByRole('button', { name: '删除 lesson-0.md' }));
    await screen.findByText('没有匹配“lesson-0”的资料');

    expect(screen.getByRole('searchbox', { name: '筛选知识库资料' })).toHaveValue('lesson-0');
    await userEvent.click(screen.getByRole('button', { name: '清空资料筛选' }));
    expect(screen.getByRole('button', { name: '查看 lesson-1.md 的切分片段' })).toBeInTheDocument();
  });

  it('streams SSE answer stages, provenance badges, and query_rewrite timing', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url === '/health') {
        return jsonResponse({
          status: 'ok', documents: 1, chunks: 2, indexed_vectors: 2,
          embedding_model: 'ollama:bge-m3',
          generation_model: 'ollama:qwen2.5:3b',
          rerank_model: 'cross_encoder:bge-reranker',
        });
      }
      if (url === '/api/v1/documents') {
        return jsonResponse([{
          document_id: 'doc-1', filename: 'rag.md', size_bytes: 256, chunk_count: 2, created_at: '2026-12-08T00:00:00Z',
        }]);
      }
      if (url === '/api/v1/query') {
        const debug = {
          query_context: { retrieval_question: '混合检索是什么？', history_turns: 1 },
          rerank_enabled: true,
          timings_ms: { query_rewrite: 18.4, bm25: 1.5, vector: 4.2, rrf: 0.4, rerank: 9.1, generation: 55.0, total: 88.6 },
          candidate_counts: { bm25: 1, vector: 1, rrf: 1, rerank: 1, final: 1 },
          stages: {
            bm25: [{ rank: 1, chunk_id: 'c1', filename: 'rag.md', page_number: 1, text: 'BM25 命中文本', score: 3.2, score_label: 'BM25' }],
            vector: [{ rank: 2, chunk_id: 'c1', filename: 'rag.md', page_number: 1, text: '向量命中文本', score: 0.14, score_label: 'cosine distance (lower is better)' }],
            rrf: [{ rank: 3, chunk_id: 'c1', filename: 'rag.md', page_number: 1, text: 'RRF 融合文本', score: 0.032, score_label: 'RRF', bm25_rank: 1, vector_rank: 2 }],
            rerank: [{ rank: 1, chunk_id: 'c1', filename: 'rag.md', page_number: 1, text: '精排候选文本', score: 0.94, score_label: 'reranker', bm25_rank: 1, vector_rank: 2, rrf_rank: 3 }],
          },
        };
        return sseResponse([
          { type: 'stage', stage: 'retrieving' },
          { type: 'evidence', sources: [{ chunk_id: 'c1', document_id: 'doc-1', filename: 'rag.md', page_number: 1, text: '依据原文', score: 0.94 }], debug },
          { type: 'stage', stage: 'generating' },
          { type: 'delta', text: '混合检索结合了 ' },
          { type: 'delta', text: 'BM25 与向量检索 [1]。' },
          { type: 'done', answer: '混合检索结合了 BM25 与向量检索 [1]。', sources: [{ chunk_id: 'c1', document_id: 'doc-1', filename: 'rag.md', page_number: 1, text: '依据原文', score: 0.94 }], debug },
        ]);
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    render(<App />);
    const header = screen.getByRole('banner');
    expect(await within(header).findByText('qwen2.5:3b')).toBeInTheDocument();
    expect(within(header).getByText('精排')).toBeInTheDocument();

    await userEvent.type(screen.getByRole('textbox', { name: '输入问题' }), '什么是混合检索？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(await screen.findByText(/混合检索结合了 BM25 与向量检索/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: '检索链路' }));
    const inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByText('18.4 ms')).toBeInTheDocument();
    expect(within(inspector).getByText('BM25 #1')).toBeInTheDocument();
    expect(within(inspector).getByText('向量 #2')).toBeInTheDocument();

    await userEvent.click(within(inspector).getByRole('button', { name: /精排相关性 RERANK/ }));
    expect(within(inspector).getByText('↑2')).toBeInTheDocument();
  });

  it('opens and filters stored document chunks in the modal', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url === '/health') return jsonResponse({ status: 'ok', documents: 1, chunks: 2, indexed_vectors: 2, embedding_model: 'ollama:bge-m3' });
      if (url === '/api/v1/documents') {
        return jsonResponse([{
          document_id: 'doc-chunks', filename: 'architecture.pdf', size_bytes: 2048, chunk_count: 2, created_at: '2026-12-08T00:00:00Z',
        }]);
      }
      if (url === '/api/v1/documents/doc-chunks/chunks?page=1&page_size=50') {
        return jsonResponse({
          document_id: 'doc-chunks', filename: 'architecture.pdf', size_bytes: 2048,
          chunk_count: 2, total_chars: 28, created_at: '2026-12-08T00:00:00Z',
          chunks: [
            { chunk_id: 'doc-chunks:0', index: 0, text: '第一页关于 BM25 索引', page_number: 1, char_count: 12 },
            { chunk_id: 'doc-chunks:1', index: 1, text: '第二页关于 Chroma 向量存储', page_number: 2, char_count: 16 },
          ],
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    render(<App />);
    const previewButton = await screen.findByRole('button', { name: '查看 architecture.pdf 的切分片段' });
    await userEvent.click(previewButton);

    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByText('第一页关于 BM25 索引')).toBeInTheDocument();
    expect(within(dialog).getByText('第二页关于 Chroma 向量存储')).toBeInTheDocument();
    expect(within(dialog).getByText('平均 14 字（12–16）')).toBeInTheDocument();
    expect(within(dialog).getByText('共 2 页')).toBeInTheDocument();

    await userEvent.type(within(dialog).getByRole('searchbox', { name: '筛选文档片段' }), 'Chroma');
    expect(within(dialog).queryByText('第一页关于 BM25 索引')).not.toBeInTheDocument();
    const highlighted = dialog.querySelector('mark.chunk-highlight');
    expect(highlighted?.textContent).toBe('Chroma');
    expect(within(dialog).getByText((_, node) => node?.tagName === 'P' && node.textContent === '第二页关于 Chroma 向量存储')).toBeInTheDocument();

    await userEvent.click(within(dialog).getByRole('button', { name: '清空片段筛选' }));
    expect(within(dialog).getByRole('searchbox', { name: '筛选文档片段' })).toHaveValue('');
    expect(within(dialog).getByText('第一页关于 BM25 索引')).toBeInTheDocument();

    await userEvent.keyboard('{Escape}');
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
  });

  it('aborts an in-flight chunk modal retry when unmounted', async () => {
    const signals: AbortSignal[] = [];
    vi.spyOn(api, 'documentChunks').mockImplementation((_docId, signal) => {
      if (signal) signals.push(signal);
      if (signals.length === 1) return Promise.reject(new Error('临时网络波动'));
      return new Promise(() => {});
    });

    const { unmount } = render(
      <DocumentChunksModal
        document={{
          document_id: 'doc-retry', filename: 'retry.md', size_bytes: 64,
          chunk_count: 1, created_at: '2026-12-08T00:00:00Z',
        }}
        onClose={vi.fn()}
      />,
    );

    const retryButton = await screen.findByRole('button', { name: '重试加载' });
    await userEvent.click(retryButton);
    expect(signals).toHaveLength(2);
    expect(signals[1].aborted).toBe(false);

    unmount();
    expect(signals[1].aborted).toBe(true);
  });

  it('preserves expanded citation state across SSE completion and shows live generation metric', async () => {
    const encoder = new TextEncoder();
    let streamController: ReadableStreamDefaultController<Uint8Array> | null = null;
    const baseDebug = {
      rerank_enabled: false,
      timings_ms: { bm25: 1.2, vector: 2.3, rrf: 0.3, rerank: 0, generation: 0, total: 3.8 },
      candidate_counts: { bm25: 1, vector: 1, rrf: 1, rerank: 0, final: 1 },
      stages: {
        bm25: [{ rank: 1, chunk_id: 'c1', filename: 'rag.md', page_number: 1, text: '候选原文', score: 2.1, score_label: 'BM25' }],
        vector: [{ rank: 1, chunk_id: 'c1', filename: 'rag.md', page_number: 1, text: '候选原文', score: 0.12, score_label: 'cosine distance' }],
        rrf: [{ rank: 1, chunk_id: 'c1', filename: 'rag.md', page_number: 1, text: '候选原文', score: 0.032, score_label: 'RRF', bm25_rank: 1, vector_rank: 1 }],
        rerank: [],
      },
    };
    const source = { chunk_id: 'c1', document_id: 'doc-1', filename: 'rag.md', page_number: 1, text: '流式依据原文', score: 0.032 };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url === '/health') return jsonResponse({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'ollama:bge-m3' });
      if (url === '/api/v1/documents') {
        return jsonResponse([{ document_id: 'doc-1', filename: 'rag.md', size_bytes: 120, chunk_count: 1, created_at: '2026-12-08T00:00:00Z' }]);
      }
      if (url === '/api/v1/query') {
        const body = new ReadableStream<Uint8Array>({
          start(controller) { streamController = controller; },
        });
        return new Response(body, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream; charset=utf-8', 'X-Request-ID': 'stream-live-1' },
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    render(<App />);
    await screen.findByText('服务已连接');
    await userEvent.type(screen.getByRole('textbox', { name: '输入问题' }), '流式引用是否稳定？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    await waitFor(() => expect(streamController).not.toBeNull());
    act(() => {
      streamController!.enqueue(encoder.encode(`data: ${JSON.stringify({ type: 'stage', stage: 'retrieving' })}\n\n`));
      streamController!.enqueue(encoder.encode(`data: ${JSON.stringify({ type: 'evidence', sources: [source], debug: baseDebug })}\n\n`));
      streamController!.enqueue(encoder.encode(`data: ${JSON.stringify({ type: 'stage', stage: 'generating' })}\n\n`));
      streamController!.enqueue(encoder.encode(`data: ${JSON.stringify({ type: 'delta', text: '流式回答引用 [1]' })}\n\n`));
    });

    // Expand source while still streaming.
    const sourceToggle = await screen.findByRole('button', { name: /01.*rag\.md/ });
    await userEvent.click(sourceToggle);
    expect(screen.getByText('流式依据原文')).toBeVisible();

    // Open inspector during streaming: generation metric should show 生成中… instead of 0.0 ms.
    await userEvent.click(screen.getByRole('button', { name: '检索链路' }));
    const inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByText('实时检索')).toBeInTheDocument();
    expect(within(inspector).getByText('生成中…')).toBeInTheDocument();

    // Finish SSE stream; expanded citation must stay open and inspector updates to final latency.
    act(() => {
      streamController!.enqueue(encoder.encode(`data: ${JSON.stringify({
        type: 'done',
        answer: '流式回答引用 [1]，已全部完成。',
        sources: [source],
        debug: { ...baseDebug, timings_ms: { ...baseDebug.timings_ms, generation: 42.5, total: 46.3 } },
      })}\n\n`));
      streamController!.close();
    });

    expect(await screen.findByText(/已全部完成/)).toBeInTheDocument();
    expect(screen.getByText('流式依据原文')).toBeVisible();
    expect(within(inspector).getByText('42.5 ms')).toBeInTheDocument();
    expect(within(inspector).queryByText('生成中…')).not.toBeInTheDocument();
  });

  it('preserves per-entry topK on retry even after changing composer topK', async () => {
    const queryBodies: Record<string, unknown>[] = [];
    let attempt = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === '/health') return jsonResponse({ status: 'ok', documents: 1, chunks: 10, indexed_vectors: 10, embedding_model: 'ollama:bge-m3' });
      if (url === '/api/v1/documents') return jsonResponse([{ document_id: 'd1', filename: 'notes.md', size_bytes: 100, chunk_count: 10, created_at: '2026-12-08T00:00:00Z' }]);
      if (url === '/api/v1/query') {
        attempt += 1;
        queryBodies.push(JSON.parse(String(init?.body)));
        if (attempt === 1) return jsonResponse({ code: 'PROVIDER_UNAVAILABLE', detail: 'Upstream busy' }, 502);
        return jsonResponse({ answer: '重试成功，沿用原 Top-K。', sources: [], debug: null });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    render(<App />);
    await screen.findByText('服务已连接');

    await userEvent.selectOptions(screen.getByRole('combobox', { name: '检索片段数' }), '8');
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '测试重试 Top-K 保留' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(await screen.findByRole('button', { name: '重新生成' })).toBeInTheDocument();
    expect(screen.getByText('Top 8')).toBeInTheDocument();

    // Change composer Top-K to 3 before retrying the earlier failed entry.
    await userEvent.selectOptions(screen.getByRole('combobox', { name: '检索片段数' }), '3');
    await userEvent.click(screen.getByRole('button', { name: '重新生成' }));

    expect(await screen.findByText('重试成功，沿用原 Top-K。')).toBeInTheDocument();
    expect(queryBodies).toHaveLength(2);
    expect(queryBodies[0]).toMatchObject({ top_k: 8 });
    expect(queryBodies[1]).toMatchObject({ top_k: 8 });
  });

  it('opens ModelSettings when clicking the active model button in the topbar', async () => {
    const config: ModelConfiguration = {
      generation: { provider: 'ollama', base_url: 'http://127.0.0.1:11434', model: 'qwen2.5:3b', api_key_configured: false },
      embedding: { provider: 'ollama', base_url: 'http://127.0.0.1:11434', model: 'bge-m3', api_key_configured: false },
      rerank: { provider: 'none', base_url: '', model: '', api_key_configured: false },
      index_requires_rebuild: false,
    };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url === '/health') {
        return jsonResponse({
          status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0,
          embedding_model: 'ollama:bge-m3', generation_model: 'ollama:qwen2.5:3b',
        });
      }
      if (url === '/api/v1/documents') return jsonResponse([]);
      throw new Error(`Unexpected URL: ${url}`);
    });
    vi.spyOn(api, 'modelSettings').mockResolvedValue(config);

    render(<App />);
    const banner = screen.getByRole('banner');
    await within(banner).findByText('qwen2.5:3b');

    await userEvent.click(screen.getByRole('button', { name: '查看或修改当前模型配置' }));
    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByRole('heading', { name: '模型设置' })).toBeInTheDocument();
  });

  it('sends custom top_k selection and toggles light/dark theme', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url === '/health') return jsonResponse({ status: 'ok', documents: 1, chunks: 10, indexed_vectors: 10, embedding_model: 'ollama:bge-m3' });
      if (url === '/api/v1/documents') return jsonResponse([{ document_id: 'd1', filename: 'notes.md', size_bytes: 100, chunk_count: 10, created_at: '2026-12-08T00:00:00Z' }]);
      if (url === '/api/v1/query') return jsonResponse({ answer: '返回 8 条候选。', sources: [], debug: null });
      throw new Error(`Unexpected URL: ${url}`);
    });

    render(<App />);
    await screen.findByText('服务已连接');

    // Theme toggle switches dataset.theme and persists on click.
    expect(document.documentElement.dataset.theme).toBe('light');
    expect(window.localStorage.getItem('rag-studio-theme')).toBeNull();
    await userEvent.click(screen.getByRole('button', { name: '切换到深色模式' }));
    expect(document.documentElement.dataset.theme).toBe('dark');
    expect(window.localStorage.getItem('rag-studio-theme')).toBe('dark');

    // Change Top-K to 8 and ask.
    await userEvent.selectOptions(screen.getByRole('combobox', { name: '检索片段数' }), '8');
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '自定义 top_k 测试' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(await screen.findByText('返回 8 条候选。')).toBeInTheDocument();

    const queryCall = fetchMock.mock.calls.find(([url]) => String(url) === '/api/v1/query');
    expect(JSON.parse(String(queryCall?.[1]?.body))).toMatchObject({ question: '自定义 top_k 测试', top_k: 8 });
  });

  it('toggles API key visibility and closes ModelSettings on backdrop click', async () => {
    const config: ModelConfiguration = {
      generation: { provider: 'openai', base_url: 'https://api.openai.com/v1', model: 'gpt-4o-mini', api_key_configured: false },
      embedding: { provider: 'ollama', base_url: 'http://127.0.0.1:11434', model: 'bge-m3', api_key_configured: false },
      rerank: { provider: 'none', base_url: '', model: '', api_key_configured: false },
      index_requires_rebuild: false,
    };
    vi.spyOn(api, 'modelSettings').mockResolvedValue(config);
    const onClose = vi.fn();
    const { container } = render(<ModelSettings onClose={onClose} onSaved={vi.fn()} />);

    const generation = within(await screen.findByRole('group', { name: '回答生成' }));
    const keyInput = generation.getByLabelText('API Key');
    expect(keyInput).toHaveAttribute('type', 'password');
    await userEvent.click(generation.getByRole('button', { name: '显示回答生成密钥' }));
    expect(keyInput).toHaveAttribute('type', 'text');
    await userEvent.click(generation.getByRole('button', { name: '隐藏回答生成密钥' }));
    expect(keyInput).toHaveAttribute('type', 'password');

    // Click backdrop overlay to close.
    fireEvent.click(container.querySelector('.settings-overlay')!);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('expands and collapses all citations at once when multiple sources are returned', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url === '/health') return jsonResponse({ status: 'ok', documents: 1, chunks: 2, indexed_vectors: 2, embedding_model: 'ollama:bge-m3' });
      if (url === '/api/v1/documents') return jsonResponse([{ document_id: 'd1', filename: 'notes.md', size_bytes: 100, chunk_count: 2, created_at: '2026-12-08T00:00:00Z' }]);
      if (url === '/api/v1/query') {
        return jsonResponse({
          answer: '综合来源 [1] 与 [2] 的结论。',
          sources: [
            { chunk_id: 'c1', document_id: 'd1', filename: 'notes.md', page_number: 1, text: '第一段原文依据', score: 0.9 },
            { chunk_id: 'c2', document_id: 'd1', filename: 'notes.md', page_number: 2, text: '第二段原文依据', score: 0.8 },
          ],
          debug: null,
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    render(<App />);
    await screen.findByText('服务已连接');
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '总结两点依据' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    const expandAll = await screen.findByRole('button', { name: '展开全部' });
    await userEvent.click(expandAll);
    expect(screen.getByText('第一段原文依据')).toBeVisible();
    expect(screen.getByText('第二段原文依据')).toBeVisible();

    await userEvent.click(screen.getByRole('button', { name: '收起全部' }));
    expect(screen.queryByText('第一段原文依据')).not.toBeInTheDocument();
  });
});
