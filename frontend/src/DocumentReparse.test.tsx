import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function workspace() {
  const pending: ((response: Response) => void)[] = [];
  let refreshed = false;
  const document = { document_id: 'original-id', filename: 'book.pdf', size_bytes: 100, chunk_count: 2, created_at: '2026-12-07T08:00:00Z' };
  const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = String(input);
    if (url === '/health') return json({ status: 'ok', documents: 1, chunks: refreshed ? 3 : 2, indexed_vectors: refreshed ? 3 : 2, embedding_model: 'fastembed:test' });
    if (url === '/api/v1/documents') return json([{ ...document, chunk_count: refreshed ? 3 : 2 }]);
    if (url.startsWith('/api/v1/index/rebuild') && init?.method === 'POST') return new Promise<Response>((resolve) => { pending.push(resolve); });
    throw new Error(`Unexpected request: ${url}`);
  });
  const { container } = render(<App />);
  return { pending, fetch, shell: container.firstElementChild!, json, setRefreshed() { refreshed = true; } };
}

async function openMaintenance() {
  await screen.findByText('book.pdf');
  expect(screen.getByText('资料维护').closest('details')).not.toHaveAttribute('open');
  await userEvent.click(screen.getByText('资料维护'));
  expect(screen.getByText('资料维护').closest('details')).toHaveAttribute('open');
}

describe('Document reparsing', () => {
  it('requests reparsing explicitly, blocks overlapping operations, and preserves scope and draft after refresh', async () => {
    const state = workspace();
    await openMaintenance();
    const scope = screen.getByRole('checkbox', { name: '提问时使用 book.pdf' });
    await userEvent.click(scope);
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '保留我的问题');
    const reparse = screen.getByRole('button', { name: '重新解析资料' });
    act(() => { fireEvent.click(reparse); fireEvent.click(reparse); });
    expect(state.pending).toHaveLength(1);
    expect(state.fetch.mock.calls.find(([url]) => String(url).startsWith('/api/v1/index/rebuild'))?.[0]).toBe('/api/v1/index/rebuild?reparse_documents=true');
    expect(screen.getByRole('button', { name: '正在重新解析…' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    expect(screen.getByLabelText('上传学习资料')).toBeDisabled();
    expect(scope).toBeDisabled();
    fireEvent.drop(state.shell, { dataTransfer: { files: [new File(['new'], 'new.md')] } });
    fireEvent.keyDown(composer, { key: 'Enter' });
    expect(state.pending).toHaveLength(1);
    expect(state.fetch.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(1);
    state.setRefreshed();
    await act(async () => { state.pending[0](state.json({ status: 'ok', chunks_reembedded: 3 })); });
    await waitFor(() => expect(screen.getByRole('button', { name: '重新解析资料' })).toBeEnabled());
    expect(composer).toHaveValue('保留我的问题');
    expect(scope).toBeChecked();
    expect(screen.getByText('3 个片段 · 100 B')).toBeInTheDocument();
  });

  it('keeps a failed reparse retry explicit and preserves the question and documents', async () => {
    const state = workspace();
    await openMaintenance();
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '失败后继续问');
    await userEvent.click(screen.getByRole('tab', { name: '资料' }));
    await userEvent.click(screen.getByRole('button', { name: '重新解析资料' }));
    await act(async () => { state.pending[0](state.json({ code: 'INDEX_REBUILD_FAILED', request_id: 'reparse-failure' }, 503)); });
    expect(screen.getByRole('alert')).toHaveTextContent('reparse-failure');
    expect(screen.getByRole('tab', { name: '问答' })).toHaveAttribute('aria-selected', 'true');
    expect(composer).toHaveValue('失败后继续问');
    expect(screen.getByText('book.pdf')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '重试重新解析' }));
    expect(state.pending).toHaveLength(2);
    const requests = state.fetch.mock.calls.filter(([url]) => String(url).startsWith('/api/v1/index/rebuild'));
    expect(requests.every(([url]) => String(url).endsWith('?reparse_documents=true'))).toBe(true);
    await act(async () => { state.pending[1](state.json({ status: 'ok', chunks_reembedded: 2 })); });
    await waitFor(() => expect(screen.getByRole('button', { name: '重新解析资料' })).toBeEnabled());
  });
});
