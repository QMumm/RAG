import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { api, ApiError, type DocumentChunkPage, type DocumentChunksResponse, type DocumentRecord } from './api';
import { DocumentChunksModal } from './DocumentChunksModal';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const documentRecord: DocumentRecord = {
  document_id: 'notes', filename: 'notes.pdf', size_bytes: 2048,
  chunk_count: 4006, created_at: '2026-12-10T00:00:00Z',
};

function response(count: number, document = documentRecord): DocumentChunksResponse {
  const chunks = Array.from({ length: count }, (_, index) => ({
    chunk_id: `${document.document_id}:${index}`, index, text: `第 ${index + 1} 段真实原文`,
    page_number: index + 1, char_count: index + 1,
  }));
  return { ...document, chunk_count: count, total_chars: count * (count + 1) / 2, chunks };
}

function serverPage(page: number, matched = 4006): DocumentChunkPage {
  const start = (page - 1) * 50;
  const chunks = Array.from({ length: Math.min(50, matched - start) }, (_, offset) => {
    const index = 4006 - matched + start + offset;
    const text = '原文 ' + (index + 1) + ' A+b & 甲';
    return { index, chunk_id: String(index), text, char_count: text.length, page_number: index + 1 };
  });
  return {
    ...documentRecord, page, page_size: 50, matched_count: matched, total_chars: 40060,
    min_chars: 2, max_chars: 30, max_page: 4006, chunks,
  };
}

describe('Server-paged document chunks', () => {
  it.each([
    ['wrong document', { document_id: 'other' }],
    ['wrong page', { page: 2 }],
    ['invalid page size', { page_size: 0 }],
    ['missing matching rows', { chunks: [] }],
    ['invalid counts', { matched_count: 4007 }],
    ['invalid statistics', { max_chars: {} }],
    ['missing metadata', { page: undefined }],
    ['null row', { chunks: [null, ...serverPage(1).chunks.slice(1)] }],
  ])('blocks %s before a partial response can reach the preview', async (_label, fields) => {
    const payload = { ...serverPage(1), ...fields };
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json(payload, {
      headers: { 'X-Request-ID': 'invalid-chunk-page' },
    }));
    await expect(api.documentChunks('notes')).rejects.toMatchObject({
      code: 'HTTP_ERROR', requestId: 'invalid-chunk-page',
    });
  });

  it('keeps an incomplete response out of the modal and retries with the same document', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(Response.json({ ...serverPage(1), chunks: [] }, {
      headers: { 'X-Request-ID': 'partial-page' },
    })).mockResolvedValueOnce(Response.json(serverPage(1)));
    render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('partial-page');
    expect(screen.queryByRole('navigation')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '重试加载' }));
    await screen.findByText('#01');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('requests only the target page and uses server totals, source indices and focus', async () => {
    const user = userEvent.setup();
    const clipboard = vi.spyOn(navigator.clipboard, 'writeText').mockResolvedValue();
    const fetchPage = vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => {
      const page = Number(new URL(String(url), 'http://localhost').searchParams.get('page'));
      return Response.json(serverPage(page));
    });
    const { container } = render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    await screen.findByText('平均 10 字（2–30）');
    expect(screen.getByText('共 4006 页')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('显示第 1–50 段，共 4006 段');
    const jump = screen.getByRole('spinbutton', { name: '跳转到片段页' });
    fireEvent.change(jump, { target: { value: '81' } });
    fireEvent.keyDown(jump, { key: 'Enter' });
    await screen.findByText('#4006');
    expect(fetchPage.mock.calls.map(([url]) => url)).toEqual([
      '/api/v1/documents/notes/chunks?page=1&page_size=50',
      '/api/v1/documents/notes/chunks?page=81&page_size=50',
    ]);
    expect(screen.getByRole('region')).toHaveFocus();
    expect(container.querySelectorAll('.chunk-item-card')).toHaveLength(6);
    expect(screen.getByRole('status')).toHaveTextContent('显示第 4001–4006 段，共 4006 段');
    await user.click(screen.getByRole('button', { name: '复制第 4006 段片段' }));
    expect(clipboard).toHaveBeenCalledWith('原文 4006 A+b & 甲');
  });

  it('debounces searches, encodes literal queries, and keeps the filter after zero matches', async () => {
    const fetchPage = vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => {
      const params = new URL(String(url), 'http://localhost').searchParams;
      const matched = params.get('q') === 'a+b & 甲' ? 51 : params.has('q') ? 0 : 4006;
      return Response.json(serverPage(Number(params.get('page')), matched));
    });
    const { container } = render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    const input = await screen.findByRole('searchbox');
    input.focus();
    fireEvent.change(input, { target: { value: 'a+b' } });
    fireEvent.change(input, { target: { value: ' a+b & 甲 ' } });
    expect(fetchPage).toHaveBeenCalledTimes(1);
    await screen.findByText('匹配 51 / 4006');
    expect(fetchPage).toHaveBeenCalledTimes(2);
    expect(input).toHaveFocus();
    expect(container.querySelector('mark')).toHaveTextContent('A+b & 甲');
    fireEvent.click(screen.getByRole('button', { name: '下一页片段' }));
    await screen.findByText('#4006');
    expect(screen.getByRole('status')).toHaveTextContent('显示第 51–51 段，共 51 段');
    fireEvent.change(input, { target: { value: '未命中' } });
    await screen.findByText('没有匹配的片段');
    expect(screen.getByText('匹配 0 / 4006')).toBeInTheDocument();
    expect(screen.getByText('平均 10 字（2–30）')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '清空片段筛选' }));
    await screen.findByText('#01');
    expect(screen.getByRole('spinbutton')).toHaveValue(1);
    expect(fetchPage.mock.calls.map(([url]) => new URL(String(url), 'http://localhost').searchParams.get('page')))
      .toEqual(['1', '1', '2', '1', '1']);
  });

  it('cancels pending pages and ignores late results during a new search', async () => {
    let resolveOld!: (value: DocumentChunkPage) => void;
    const old = new Promise<DocumentChunkPage>((resolve) => { resolveOld = resolve; });
    const load = vi.spyOn(api, 'documentChunks').mockResolvedValueOnce(serverPage(1))
      .mockReturnValueOnce(old).mockResolvedValueOnce(serverPage(1, 1));
    render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: '下一页片段' }));
    const input = screen.getByRole('searchbox');
    input.focus();
    fireEvent.change(input, { target: { value: '第 4006 页' } });
    expect(load.mock.calls[1][1]?.aborted).toBe(true);
    await screen.findByText('#4006');
    await act(async () => { resolveOld(serverPage(2)); });
    expect(screen.getByText('匹配 1 / 4006')).toBeInTheDocument();
    expect(screen.queryByText('#51')).not.toBeInTheDocument();
    expect(input).toHaveFocus();
  });

  it('retries the failed filtered page and accepts a page clamped after reprocessing', async () => {
    const load = vi.spyOn(api, 'documentChunks').mockResolvedValueOnce(serverPage(1))
      .mockResolvedValueOnce(serverPage(1, 51))
      .mockRejectedValueOnce(new ApiError('请求未完成', 'NETWORK_ERROR', 0, 'request-42'))
      .mockResolvedValueOnce(serverPage(1, 1));
    render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    fireEvent.change(await screen.findByRole('searchbox'), { target: { value: '原文' } });
    await screen.findByText('匹配 51 / 4006');
    fireEvent.click(screen.getByRole('button', { name: '下一页片段' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('request-42');
    expect(screen.queryByText('#3956')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '重试加载' }));
    await screen.findByText('#4006');
    expect(load.mock.calls.slice(-2).map((args) => args.slice(2))).toEqual([[2, '原文'], [2, '原文']]);
    expect(screen.getByRole('spinbutton')).toHaveValue(1);
    expect(screen.getByRole('status')).toHaveTextContent('显示第 1–1 段，共 1 段');
  });
});

describe('Stored document chunk pagination', () => {
  it('bounds rendered cards and reaches the final page directly with correct copying and keyboard focus', async () => {
    const user = userEvent.setup();
    const clipboard = vi.spyOn(navigator.clipboard, 'writeText').mockResolvedValue();
    vi.spyOn(api, 'documentChunks').mockResolvedValue(response(4006));
    const { container } = render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    await screen.findByText('第 1 段真实原文');
    expect(container.querySelectorAll('.chunk-item-card')).toHaveLength(50);
    expect(screen.queryByText('第 51 段真实原文')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '上一页片段' })).toBeDisabled();
    expect(screen.getByRole('status')).toHaveTextContent('显示第 1–50 段，共 4006 段');

    const body = screen.getByRole('region', { name: '文档片段内容' });
    body.scrollTop = 600;
    const jump = screen.getByRole('spinbutton', { name: '跳转到片段页' });
    fireEvent.change(jump, { target: { value: '8' } });
    fireEvent.change(jump, { target: { value: '81' } });
    expect(screen.getByText('第 1 段真实原文')).toBeInTheDocument();
    jump.focus();
    fireEvent.keyDown(jump, { key: 'Enter' });
    expect(screen.getByText('第 4006 段真实原文')).toBeInTheDocument();
    expect(container.querySelectorAll('.chunk-item-card')).toHaveLength(6);
    expect(screen.getByRole('status')).toHaveTextContent('显示第 4001–4006 段，共 4006 段');
    expect(screen.getByRole('button', { name: '下一页片段' })).toBeDisabled();
    expect(body.scrollTop).toBe(0);
    expect(body).toHaveFocus();

    await user.click(screen.getByRole('button', { name: '复制第 4006 段片段' }));
    expect(clipboard).toHaveBeenLastCalledWith('第 4006 段真实原文');
    await user.click(screen.getByRole('button', { name: '上一页片段' }));
    expect(screen.getByText('第 3951 段真实原文')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '复制第 3951 段片段' }));
    expect(clipboard).toHaveBeenLastCalledWith('第 3951 段真实原文');
  });

  it('filters the full document, resets pages, and recovers after zero matches or clearing', async () => {
    vi.spyOn(api, 'documentChunks').mockResolvedValue(response(121));
    const { container } = render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    await screen.findByText('第 1 段真实原文');
    fireEvent.click(screen.getByRole('button', { name: '下一页片段' }));
    expect(screen.getByText('第 51 段真实原文')).toBeInTheDocument();
    const filter = screen.getByRole('searchbox', { name: '筛选文档片段' });
    fireEvent.change(filter, { target: { value: '第 121 页' } });
    expect(screen.getByText('第 121 段真实原文')).toBeInTheDocument();
    expect(container.querySelectorAll('.chunk-item-card')).toHaveLength(1);
    expect(screen.getByRole('status')).toHaveTextContent('显示第 1–1 段，共 1 段');

    fireEvent.change(filter, { target: { value: '没有这个关键词' } });
    expect(screen.getByText('没有匹配的片段')).toBeInTheDocument();
    expect(screen.queryByRole('navigation', { name: '文档片段分页' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '清空片段筛选' }));
    expect(screen.getByText('第 1 段真实原文')).toBeInTheDocument();
    expect(container.querySelectorAll('.chunk-item-card')).toHaveLength(50);
    expect(screen.getByRole('spinbutton', { name: '跳转到片段页' })).toHaveValue(1);
  });

  it('computes large-document statistics without spreading the full array into arguments', async () => {
    vi.spyOn(api, 'documentChunks').mockResolvedValue(response(150000));
    const { container } = render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    await screen.findByText('第 1 段真实原文');
    expect(screen.getByText('平均 75001 字（1–150000）')).toBeInTheDocument();
    expect(screen.getByText('共 150000 页')).toBeInTheDocument();
    expect(container.querySelectorAll('.chunk-item-card')).toHaveLength(50);
  });

  it('discards the previous document and ignores a late response when documents change', async () => {
    let resolveOld!: (value: DocumentChunksResponse) => void;
    const oldRequest = new Promise<DocumentChunksResponse>((resolve) => { resolveOld = resolve; });
    const documentB = { ...documentRecord, document_id: 'other', filename: 'other.pdf' };
    const calls: AbortSignal[] = [];
    vi.spyOn(api, 'documentChunks').mockImplementation((id, signal) => {
      if (signal) calls.push(signal);
      if (id === documentRecord.document_id && calls.length > 1) return oldRequest;
      return Promise.resolve(response(id === documentRecord.document_id ? 121 : 2, id === documentRecord.document_id ? documentRecord : documentB));
    });
    const view = render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    await screen.findByText('第 1 段真实原文');
    fireEvent.click(screen.getByRole('button', { name: '下一页片段' }));
    fireEvent.change(screen.getByRole('searchbox', { name: '筛选文档片段' }), { target: { value: '第 121 页' } });
    view.rerender(<DocumentChunksModal document={documentB} onClose={vi.fn()} />);
    await screen.findByText('第 2 段真实原文');
    expect(screen.getByRole('searchbox', { name: '筛选文档片段' })).toHaveValue('');
    expect(screen.getByRole('spinbutton', { name: '跳转到片段页' })).toHaveValue(1);

    view.rerender(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    await screen.findByText('正在加载文档片段…');
    expect(screen.queryByRole('searchbox', { name: '筛选文档片段' })).not.toBeInTheDocument();
    expect(screen.queryByRole('navigation', { name: '文档片段分页' })).not.toBeInTheDocument();
    expect(screen.queryByText('共 2 段')).not.toBeInTheDocument();
    view.rerender(<DocumentChunksModal document={documentB} onClose={vi.fn()} />);
    await screen.findByText('第 2 段真实原文');
    await act(async () => { resolveOld(response(121)); });
    await waitFor(() => expect(screen.getByRole('heading', { name: 'other.pdf' })).toBeInTheDocument());
    expect(screen.queryByText('第 121 段真实原文')).not.toBeInTheDocument();
    expect(calls[2].aborted).toBe(true);
  });
});
