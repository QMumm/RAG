import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function response(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

describe('RAG workbench', () => {
  it.each(['success', 'failure'] as const)('blocks concurrent upload entry points and accepts another batch after %s', async (outcome) => {
    const pendingUploads: ((result: Response) => void)[] = [];
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents') && init?.method === 'POST') return new Promise<Response>((resolve) => { pendingUploads.push(resolve); });
      if (url.includes('/api/v1/documents')) return response([]);
      throw new Error(`Unexpected request: ${url}`);
    });
    const { container } = render(<App />);
    await screen.findByText('服务已连接');
    const file = new File(['lesson'], 'lesson.md', { type: 'text/markdown' });
    const shell = container.firstElementChild!;
    act(() => {
      fireEvent.drop(shell, { dataTransfer: { files: [file] } });
      fireEvent.drop(shell, { dataTransfer: { files: [file] } });
    });
    expect(pendingUploads).toHaveLength(1);
    expect(screen.getByLabelText('上传学习资料')).toBeDisabled();
    for (const name of ['添加', '添加更多资料', '上传第一份资料', '上传资料']) {
      expect(screen.getByRole('button', { name })).toBeDisabled();
    }
    await act(async () => {
      pendingUploads[0](outcome === 'success'
        ? response({ document_id: 'one', filename: 'lesson.md' }, 201)
        : response({ code: 'INVALID_DOCUMENT', detail: 'Invalid document' }, 400));
    });
    await waitFor(() => expect(screen.getByLabelText('上传学习资料')).toBeEnabled());
    fireEvent.drop(shell, { dataTransfer: { files: [file] } });
    expect(pendingUploads).toHaveLength(2);
    await act(async () => { pendingUploads[1](response({ document_id: 'two', filename: 'lesson.md' }, 201)); });
    await waitFor(() => expect(screen.getByLabelText('上传学习资料')).toBeEnabled());
    expect(fetchMock.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(2);
  });

  it.each([
    ['切分策略', 'fixed'], ['片段长度', '300'], ['重叠字符', '20'],
  ])('invalidates an existing preview when %s changes', async (label, value) => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/chunk-preview')) return response({ filename: 'preview.md', strategy: 'paragraph', max_chars: 800, overlap: 120, chunk_count: 1, chunks: [{ index: 0, text: 'Old preview evidence', page_number: null }] });
      throw new Error(`Unexpected request: ${url}`);
    });
    render(<App />);
    await userEvent.click(screen.getByRole('button', { name: '切分实验' }));
    await userEvent.upload(screen.getByLabelText('选择切分实验文件'), new File(['lesson'], 'preview.md', { type: 'text/markdown' }));
    expect(await screen.findByText('Old preview evidence')).toBeInTheDocument();
    expect(screen.getByLabelText('本次预览参数')).toHaveTextContent('段落感知 · 长度 800 · 重叠 120');
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
    expect(screen.queryByText('Old preview evidence')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('本次预览参数')).not.toBeInTheDocument();
  });

  it('clears the old preview during a new attempt and keeps it cleared when the attempt fails', async () => {
    let previewCalls = 0;
    let finishPreview!: (result: Response) => void;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/chunk-preview')) {
        previewCalls += 1;
        return previewCalls === 1
          ? response({ filename: 'preview.md', strategy: 'fixed', max_chars: 250, overlap: 40, chunk_count: 1, chunks: [{ index: 0, text: 'Previous file evidence', page_number: null }] })
          : new Promise<Response>((resolve) => { finishPreview = resolve; });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    render(<App />);
    await userEvent.click(screen.getByRole('button', { name: '切分实验' }));
    const previewInput = screen.getByLabelText('选择切分实验文件');
    await userEvent.upload(previewInput, new File(['first'], 'preview.md', { type: 'text/markdown' }));
    expect(await screen.findByText('Previous file evidence')).toBeInTheDocument();
    expect(screen.getByLabelText('本次预览参数')).toHaveTextContent('固定长度 · 长度 250 · 重叠 40');
    await userEvent.upload(previewInput, new File(['second'], 'another.md', { type: 'text/markdown' }));
    expect(screen.getByRole('button', { name: '正在预览…' })).toBeDisabled();
    expect(previewInput).toBeDisabled();
    expect(screen.getByLabelText('切分策略')).toBeDisabled();
    expect(screen.getByLabelText('片段长度')).toBeDisabled();
    expect(screen.getByLabelText('重叠字符')).toBeDisabled();
    expect(screen.queryByText('Previous file evidence')).not.toBeInTheDocument();
    await act(async () => { finishPreview(response({ code: 'INVALID_DOCUMENT', detail: 'Invalid document' }, 400)); });
    expect(await screen.findByRole('alert')).toHaveTextContent('无法解析这份资料');
    expect(screen.queryByText('Previous file evidence')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('本次预览参数')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '选择文件预览' })).toBeEnabled();
  });

  it.each([
    ['success', 'success'], ['failure', 'success'],
    ['success', 'failure'], ['failure', 'failure'],
  ] as const)('ignores an old refresh %s returned after the latest refresh %s', async (oldOutcome, latestOutcome) => {
    const freshDocument = { document_id: 'fresh', filename: 'fresh.md', size_bytes: 10, chunk_count: 1, created_at: new Date().toISOString() };
    const staleDocument = { ...freshDocument, document_id: 'stale', filename: 'stale.md' };
    let finishOldHealth!: (result: Response) => void;
    let finishOldDocuments!: (result: Response) => void;
    let healthCalls = 0;
    let documentCalls = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) {
        healthCalls += 1;
        if (healthCalls === 1) return new Promise<Response>((resolve) => { finishOldHealth = resolve; });
        return latestOutcome === 'success'
          ? response({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'ollama:fresh' })
          : response({ detail: 'latest failure', code: 'SERVICE_NOT_READY', request_id: 'latest-refresh' }, 503);
      }
      if (url.includes('/api/v1/documents') && init?.method === 'POST') return response(freshDocument, 201);
      if (url.includes('/api/v1/documents')) {
        documentCalls += 1;
        if (documentCalls === 1) return new Promise<Response>((resolve) => { finishOldDocuments = resolve; });
        return response([freshDocument]);
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    await userEvent.upload(screen.getByLabelText('上传学习资料'), new File(['fresh'], 'fresh.md', { type: 'text/markdown' }));
    expect(await screen.findByRole('button', { name: '删除 fresh.md' })).toBeInTheDocument();
    await act(async () => {
      finishOldHealth(oldOutcome === 'success'
        ? response({ status: 'needs_rebuild', documents: 1, chunks: 8, indexed_vectors: 0, embedding_model: 'ollama:stale' })
        : response({ detail: 'obsolete failure', code: 'SERVICE_NOT_READY', request_id: 'obsolete-refresh' }, 503));
      finishOldDocuments(oldOutcome === 'success'
        ? response([staleDocument])
        : response({ detail: 'obsolete failure', code: 'SERVICE_NOT_READY', request_id: 'obsolete-refresh' }, 503));
    });

    expect(screen.getByRole('button', { name: '删除 fresh.md' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '删除 stale.md' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '重建索引' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '刷新工作区' })).toBeEnabled();
    if (latestOutcome === 'success') {
      expect(screen.getByText('服务已连接')).toBeInTheDocument();
      expect(screen.getByText('ollama:fresh')).toBeInTheDocument();
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    } else {
      expect(screen.getByText('等待连接')).toBeInTheDocument();
      expect(screen.getByRole('alert')).toHaveTextContent('latest-refresh');
      expect(screen.getByRole('alert')).not.toHaveTextContent('obsolete-refresh');
    }
    expect(healthCalls).toBe(2);
    expect(documentCalls).toBe(2);
  });

  it('waits for an ordinary Enter before sending while using an IME', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/query')) return response({ answer: '普通回车后才发送。', sources: [], debug: null });
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '中文输入中的问题');
    fireEvent.keyDown(composer, { key: 'Enter', isComposing: true });
    fireEvent.keyDown(composer, { key: 'Enter', keyCode: 229 });
    fireEvent.keyDown(composer, { key: 'Enter', shiftKey: true });

    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/api/v1/query'))).toHaveLength(0);
    expect(composer).toHaveValue('中文输入中的问题');
    fireEvent.keyDown(composer, { key: 'Enter' });
    expect(await screen.findByText('普通回车后才发送。')).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/api/v1/query'))).toHaveLength(1);
  });

  it.each(['success', 'failure'] as const)('ignores an old query %s after starting a new conversation', async (outcome) => {
    const pendingQueries: ((result: Response) => void)[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/query')) return new Promise<Response>((resolve) => { pendingQueries.push(resolve); });
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '同一个问题');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(pendingQueries).toHaveLength(1);
    await userEvent.click(screen.getByRole('button', { name: '新建对话' }));
    expect(composer).toHaveValue('');
    await userEvent.type(composer, '同一个问题');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeEnabled();
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(pendingQueries).toHaveLength(2);

    await act(async () => {
      pendingQueries[0](outcome === 'success'
        ? response({ answer: '旧对话的回答。', sources: [], debug: null })
        : response({ detail: '旧对话的错误。', code: 'PROVIDER_UNAVAILABLE' }, 502));
    });
    expect(screen.queryByText('旧对话的回答。')).not.toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(composer).toHaveValue('');
    expect(within(screen.getByRole('article')).getByText('同一个问题')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '发送问题' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '停止回答' })).toBeEnabled();
    expect(screen.getByRole('status')).toHaveTextContent('正在检索你的资料');

    await act(async () => {
      pendingQueries[1](response({ answer: '新对话的回答。', sources: [], debug: null }));
    });
    expect(await screen.findByText('新对话的回答。')).toBeInTheDocument();
    expect(screen.queryByText('旧对话的回答。')).not.toBeInTheDocument();
    expect(within(screen.getByRole('article')).queryByRole('status')).not.toBeInTheDocument();
    expect(composer).toHaveValue('');
  });

  it('submits a question and displays the answer, source, and retrieval stages', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch');
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 1, chunks: 2, indexed_vectors: 2, embedding_model: 'ollama:bge-m3' });
      if (url.includes('/api/v1/documents')) return response([{ document_id: 'doc-1', filename: 'lesson.md', size_bytes: 120, chunk_count: 2, created_at: new Date().toISOString() }]);
      if (url.includes('/api/v1/query')) {
        expect(JSON.parse(String(init?.body))).toMatchObject({ question: 'RRF 是什么？', include_debug: true });
        return response({
          answer: 'RRF 按排名融合候选。',
          sources: [{ chunk_id: 'c1', document_id: 'doc-1', filename: 'lesson.md', page_number: null, text: 'RRF 使用倒数排名。', score: 0.03 }],
          debug: { rerank_enabled: false, timings_ms: { bm25: 1, vector: 2, rrf: 1, rerank: 0, generation: 4, total: 8 }, candidate_counts: { bm25: 1, vector: 1, rrf: 1, rerank: 0, final: 1 }, stages: { bm25: [], vector: [], rrf: [{ rank: 1, chunk_id: 'c1', filename: 'lesson.md', page_number: null, text: 'RRF 使用倒数排名。', score: 0.03 }], rerank: [] } },
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    await userEvent.type(await screen.findByRole('textbox', { name: '输入问题' }), 'RRF 是什么？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(await screen.findByText('RRF 按排名融合候选。')).toBeInTheDocument();
    expect(screen.getAllByText('lesson.md').length).toBeGreaterThan(0);
    expect(screen.queryByRole('heading', { name: '检索链路' })).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '检索链路' }));
    expect(screen.getByRole('heading', { name: '检索链路' })).toBeInTheDocument();
    const metrics = screen.getByLabelText('检索耗时与候选统计');
    expect(within(metrics).getByText('8.0 ms')).toBeInTheDocument();
    expect(within(metrics).getByText('未启用')).toBeInTheDocument();
    expect(within(metrics).getByText(/重排 0，最终引用 1/)).toBeInTheDocument();
    expect(screen.getByText('RRF 使用倒数排名。')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /排名融合 RRF/ }));
    expect(screen.queryByText('RRF 使用倒数排名。')).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /排名融合 RRF/ }));
    expect(screen.getByText('RRF 使用倒数排名。')).toBeInTheDocument();
  });

  it('previews a file with custom settings without adding it to the library', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/chunk-preview')) return response({ filename: 'preview.md', strategy: 'markdown_heading', max_chars: 200, overlap: 20, chunk_count: 1, chunks: [{ index: 0, text: '# Heading content', page_number: null }] });
      throw new Error(`Unexpected request: ${url}`);
    });
    render(<App />);
    await userEvent.click(screen.getByRole('button', { name: '切分实验' }));
    await userEvent.selectOptions(screen.getByRole('combobox', { name: '切分策略' }), 'markdown_heading');
    const length = screen.getByRole('spinbutton', { name: '片段长度' });
    await userEvent.clear(length);
    expect(screen.getByRole('button', { name: '选择文件预览' })).toBeDisabled();
    await userEvent.type(length, '200');
    const overlap = screen.getByRole('spinbutton', { name: '重叠字符' });
    await userEvent.clear(overlap);
    await userEvent.type(overlap, '200');
    expect(screen.getByRole('button', { name: '选择文件预览' })).toBeDisabled();
    await userEvent.clear(overlap);
    await userEvent.type(overlap, '20');
    expect(screen.getByRole('button', { name: '选择文件预览' })).toBeEnabled();
    await userEvent.upload(screen.getByLabelText('选择切分实验文件'), new File(['# Heading content'], 'preview.md', { type: 'text/markdown' }));
    expect(await screen.findByText('# Heading content')).toBeInTheDocument();
    const previewCall = fetchMock.mock.calls.find(([url]) => String(url).includes('/chunk-preview'));
    expect(String(previewCall?.[0])).toContain('strategy=markdown_heading&max_chars=200&overlap=20');
    expect((previewCall?.[1]?.body as FormData).get('file')).toBeInstanceOf(File);
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).includes('/documents') && init?.method === 'POST')).toBe(false);
  });

  it('shows a connection hint when the health endpoint is unavailable', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'));
    render(<App />);
    await waitFor(() => expect(screen.getAllByText(/连接不到 RAG 服务/).length).toBeGreaterThan(0));
  });

  it('refreshes successful files and reports failures in a partial batch upload', async () => {
    let uploadAttempts = 0;
    let documentRefreshes = 0;
    const uploadedDocuments = [] as {
      document_id: string; filename: string; size_bytes: number; chunk_count: number; created_at: string;
    }[];
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) {
        return response({ status: 'ok', documents: uploadedDocuments.length, chunks: uploadedDocuments.length, indexed_vectors: uploadedDocuments.length, embedding_model: 'ollama:test' });
      }
      if (url.includes('/api/v1/documents') && init?.method === 'POST') {
        uploadAttempts += 1;
        if (uploadAttempts === 1) {
          const file = (init.body as FormData).get('file') as File;
          const document = { document_id: 'doc-1', filename: file.name, size_bytes: file.size, chunk_count: 1, created_at: new Date().toISOString() };
          uploadedDocuments.push(document);
          return response(document, 201);
        }
        return response({ detail: '第二个文件解析失败' }, 400);
      }
      if (url.includes('/api/v1/documents')) {
        documentRefreshes += 1;
        return response(uploadedDocuments);
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    const uploadInput = await screen.findByLabelText('上传学习资料');
    await userEvent.upload(uploadInput, [
      new File(['first'], 'first.md', { type: 'text/markdown' }),
      new File(['second'], 'second.md', { type: 'text/markdown' }),
    ]);

    expect(await screen.findByRole('button', { name: '删除 first.md' })).toBeInTheDocument();
    expect(await screen.findByRole('alert')).toHaveTextContent('第二个文件解析失败');
    expect(screen.queryByRole('button', { name: '删除 second.md' })).not.toBeInTheDocument();
    expect(uploadAttempts).toBe(2);
    expect(documentRefreshes).toBe(2);
    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/api/v1/documents') && !String(url).includes('chunk-preview'))).toHaveLength(4);
  });

  it('keeps a failed question in the conversation so its reply can be retried', async () => {
    let queryAttempts = 0;
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/query')) {
        expect(JSON.parse(String(init?.body))).toMatchObject({ question: '如何解释向量检索？' });
        queryAttempts += 1;
        return queryAttempts === 1
          ? response({ detail: '服务暂时不可用' }, 503)
          : response({ answer: '向量检索会比较语义向量。', sources: [], debug: null });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    const composer = await screen.findByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '如何解释向量检索？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('服务暂时不可用');
    expect(composer).toHaveValue('');
    expect(within(screen.getByRole('article')).getByText('如何解释向量检索？')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '重新生成' })).toBeEnabled();

    await userEvent.click(screen.getByRole('button', { name: '重新生成' }));
    expect(await screen.findByText('向量检索会比较语义向量。')).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(composer).toHaveValue('');
    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(queryAttempts).toBe(2);
    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/api/v1/query'))).toHaveLength(2);
  });

  it('preserves an unsent draft when asking a suggested question', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/query')) {
        expect(JSON.parse(String(init?.body))).toMatchObject({ question: 'RAG 的两个阶段是什么？' });
        return response({ answer: '先检索，再生成。', sources: [], debug: null });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    const composer = await screen.findByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '我还没提交的草稿');
    await userEvent.click(screen.getByRole('button', { name: /RAG 的两个阶段是什么/ }));

    expect(await screen.findByText('先检索，再生成。')).toBeInTheDocument();
    expect(composer).toHaveValue('我还没提交的草稿');
    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/api/v1/query'))).toHaveLength(1);
  });

  it('announces while a query is still running', async () => {
    let finishQuery!: (result: Response) => void;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/query')) return new Promise<Response>((resolve) => { finishQuery = resolve; });
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    await userEvent.type(await screen.findByRole('textbox', { name: '输入问题' }), 'RAG 怎么检索？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(await screen.findByRole('status')).toHaveTextContent('正在检索你的资料');
    finishQuery(response({ answer: '检索完成。', sources: [], debug: null }));
    expect(await screen.findByText('检索完成。')).toBeInTheDocument();
    expect(within(screen.getByRole('article')).queryByRole('status')).not.toBeInTheDocument();
  });

  it('offers rebuild after a stale-health conflict and lets a failed rebuild be retried', async () => {
    let queryAttempts = 0;
    let rebuildAttempts = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([{ document_id: 'doc-1', filename: 'keep.md', size_bytes: 100, chunk_count: 1, created_at: new Date().toISOString() }]);
      if (url.includes('/api/v1/query')) {
        queryAttempts += 1;
        expect(JSON.parse(String(init?.body)).question).toBe('保留这个问题');
        return queryAttempts === 1
          ? response({ detail: 'Embedding changed', code: 'INDEX_REBUILD_REQUIRED', request_id: 'query-id' }, 409)
          : response({ answer: '已恢复查询。', sources: [], debug: null });
      }
      if (url.includes('/api/v1/index/rebuild')) {
        rebuildAttempts += 1;
        return rebuildAttempts === 1
          ? response({ detail: 'storage failed', code: 'INDEX_REBUILD_FAILED', request_id: 'rebuild-id' }, 503)
          : response({ status: 'ok', chunks_reembedded: 1 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    const composer = await screen.findByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '保留这个问题');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    const conflict = await screen.findByRole('alert');
    expect(conflict).toHaveTextContent('query-id');
    expect(rebuildAttempts).toBe(0);
    expect(composer).toHaveValue('');
    expect(within(screen.getByRole('article')).getByText('保留这个问题')).toBeInTheDocument();
    await userEvent.click(within(conflict).getByRole('button', { name: '重建索引' }));
    const failure = await screen.findByRole('alert');
    expect(failure).toHaveTextContent('原索引已保留');
    expect(failure).toHaveTextContent('rebuild-id');
    expect(screen.getByRole('button', { name: '删除 keep.md' })).toBeInTheDocument();
    await userEvent.click(within(failure).getByRole('button', { name: '重试重建' }));
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument());
    expect(rebuildAttempts).toBe(2);
    expect(queryAttempts).toBe(1);
    expect(composer).toHaveValue('');
    expect(within(screen.getByRole('article')).getByText('保留这个问题')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '重新生成' }));
    expect(await screen.findByText('已恢复查询。')).toBeInTheDocument();
    expect(composer).toHaveValue('');
  });

  it('rechecks a lost connection while preserving documents and the submitted question', async () => {
    let queryAttempts = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents')) return response([{ document_id: 'doc-1', filename: 'keep.md', size_bytes: 100, chunk_count: 1, created_at: new Date().toISOString() }]);
      if (url.includes('/api/v1/query')) {
        queryAttempts += 1;
        throw new TypeError('offline');
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    const composer = await screen.findByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '等连接恢复再问');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    const notice = await screen.findByRole('alert');
    expect(notice).toHaveTextContent('连接不到 RAG 服务');
    expect(screen.getByRole('button', { name: '删除 keep.md' })).toBeInTheDocument();
    await userEvent.click(within(notice).getByRole('button', { name: '检查连接' }));
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument());
    expect(screen.getByText('服务已连接')).toBeInTheDocument();
    expect(composer).toHaveValue('');
    expect(within(screen.getByRole('article')).getByText('等连接恢复再问')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '重新生成' })).toBeEnabled();
    expect(queryAttempts).toBe(1);
  });

  it('shows actionable upload failures and their request identifiers', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'ollama:test' });
      if (url.includes('/api/v1/documents') && init?.method === 'POST') return response({ detail: 'too large', code: 'FILE_TOO_LARGE', request_id: 'upload-id' }, 413);
      if (url.includes('/api/v1/documents')) return response([]);
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    await userEvent.upload(await screen.findByLabelText('上传学习资料'), new File(['large'], 'large.md', { type: 'text/markdown' }));
    const notice = await screen.findByRole('alert');
    expect(notice).toHaveTextContent('缩小文件后重新选择上传');
    expect(notice).toHaveTextContent('upload-id');
    expect(fetchMock.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(1);
  });
});
