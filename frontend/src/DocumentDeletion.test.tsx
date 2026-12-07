import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function response(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function workspace() {
  let documents = [{ document_id: 'doc-1', filename: 'notes.md', size_bytes: 10, chunk_count: 1, created_at: '2026-12-06T08:00:00Z' }];
  const pendingDeletes: ((result: Response) => void)[] = [];
  const pendingQueries: ((result: Response) => void)[] = [];
  const pendingUploads: ((result: Response) => void)[] = [];
  const pendingRebuilds: ((result: Response) => void)[] = [];
  const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = String(input);
    if (url === '/health') return response({ status: 'needs_rebuild', documents: documents.length, chunks: documents.length, indexed_vectors: 0, embedding_model: 'ollama:test' });
    if (url === '/api/v1/documents' && init?.method === 'POST') return new Promise<Response>((resolve) => { pendingUploads.push(resolve); });
    if (url === '/api/v1/documents') return response(documents);
    if (url === '/api/v1/documents/doc-1' && init?.method === 'DELETE') return new Promise<Response>((resolve) => {
      pendingDeletes.push((result) => { if (result.ok) documents = []; resolve(result); });
    });
    if (url === '/api/v1/query') return new Promise<Response>((resolve) => { pendingQueries.push(resolve); });
    if (url === '/api/v1/index/rebuild') return new Promise<Response>((resolve) => { pendingRebuilds.push(resolve); });
    throw new Error(`Unexpected request: ${url}`);
  });
  return { pendingDeletes, pendingQueries, pendingUploads, pendingRebuilds, fetchMock };
}

describe('Document deletion', () => {
  it.each(['success', 'failure'] as const)('prevents repeated deletes and conflicting operations until deletion %s', async (outcome) => {
    const state = workspace();
    const { container } = render(<App />);
    const deleteButton = await screen.findByRole('button', { name: '删除 notes.md' });
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '保留问题草稿');
    const rebuildButton = screen.getByRole('button', { name: '重建索引' });
    act(() => {
      fireEvent.click(deleteButton);
      fireEvent.click(deleteButton);
      fireEvent.keyDown(composer, { key: 'Enter' });
      fireEvent.drop(container.firstElementChild!, { dataTransfer: { files: [new File(['new'], 'new.md')] } });
      fireEvent.click(rebuildButton);
    });
    expect(state.pendingDeletes).toHaveLength(1);
    expect(state.pendingQueries).toHaveLength(0);
    expect(state.pendingUploads).toHaveLength(0);
    expect(state.pendingRebuilds).toHaveLength(0);
    expect(deleteButton).toBeDisabled();
    expect(screen.getByRole('status')).toHaveTextContent('正在删除 notes.md');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    expect(screen.getByLabelText('上传学习资料')).toBeDisabled();
    expect(rebuildButton).toBeDisabled();
    expect(screen.getByRole('button', { name: '模型设置' })).toBeDisabled();
    await act(async () => {
      state.pendingDeletes[0](outcome === 'success'
        ? new Response(null, { status: 204 })
        : response({ code: 'INTERNAL_ERROR', detail: 'Delete failed', request_id: 'delete-id' }, 500));
    });
    await waitFor(() => expect(screen.queryByText('正在删除 notes.md…')).not.toBeInTheDocument());
    expect(composer).toHaveValue('保留问题草稿');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeEnabled();
    expect(screen.getByLabelText('上传学习资料')).toBeEnabled();
    if (outcome === 'success') {
      expect(screen.queryByRole('button', { name: '删除 notes.md' })).not.toBeInTheDocument();
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    } else {
      expect(screen.getByRole('alert')).toHaveTextContent('delete-id');
      const retryButton = screen.getByRole('button', { name: '删除 notes.md' });
      expect(retryButton).toBeEnabled();
      await userEvent.click(retryButton);
      expect(state.pendingDeletes).toHaveLength(2);
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      await act(async () => { state.pendingDeletes[1](new Response(null, { status: 204 })); });
      await waitFor(() => expect(screen.queryByRole('button', { name: '删除 notes.md' })).not.toBeInTheDocument());
    }
    expect(state.fetchMock.mock.calls.filter(([, init]) => init?.method === 'DELETE')).toHaveLength(outcome === 'success' ? 1 : 2);
  });

  it.each(['query', 'upload', 'rebuild'] as const)('does not begin deletion while a %s is running', async (operation) => {
    const state = workspace();
    const { container } = render(<App />);
    const deleteButton = await screen.findByRole('button', { name: '删除 notes.md' });
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '正在处理的问题');
    act(() => {
      if (operation === 'query') fireEvent.keyDown(composer, { key: 'Enter' });
      if (operation === 'upload') fireEvent.drop(container.firstElementChild!, { dataTransfer: { files: [new File(['new'], 'new.md')] } });
      if (operation === 'rebuild') fireEvent.click(screen.getByRole('button', { name: '重建索引' }));
      fireEvent.click(deleteButton);
    });
    expect(state.pendingDeletes).toHaveLength(0);
    expect(deleteButton).toBeDisabled();
    await act(async () => {
      if (operation === 'query') state.pendingQueries[0](response({ answer: '已完成查询', sources: [], debug: null }));
      if (operation === 'upload') state.pendingUploads[0](response({ document_id: 'new', filename: 'new.md' }, 201));
      if (operation === 'rebuild') state.pendingRebuilds[0](response({ status: 'ok', chunks_reembedded: 1 }));
    });
    await waitFor(() => expect(deleteButton).toBeEnabled());
    await userEvent.click(deleteButton);
    expect(state.pendingDeletes).toHaveLength(1);
    await act(async () => { state.pendingDeletes[0](new Response(null, { status: 204 })); });
    await waitFor(() => expect(screen.queryByRole('button', { name: '删除 notes.md' })).not.toBeInTheDocument());
  });
});
