import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from './App';
import { api, ApiError, type DocumentRecord, type Health, type QueryResult } from './api';

const operations = ['query', 'upload', 'rebuild', 'delete'] as const;
type Operation = typeof operations[number];
const document: DocumentRecord = {
  document_id: 'notes', filename: 'notes.md', size_bytes: 12, chunk_count: 1, created_at: '2026-12-07T08:00:00Z',
};
const health: Health = { status: 'needs_rebuild', documents: 1, chunks: 1, indexed_vectors: 0, embedding_model: 'ollama:test' };

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((success, failure) => { resolve = success; reject = failure; });
  return { promise, resolve, reject };
}

function pendingRequests<T>(operation: Operation, attempts: Operation[]) {
  const requests: ReturnType<typeof deferred<T>>[] = [];
  return {
    requests,
    start: () => {
      attempts.push(operation);
      const pending = deferred<T>();
      requests.push(pending);
      return pending.promise;
    },
  };
}

async function workspace() {
  const attempts: Operation[] = [];
  const query = pendingRequests<QueryResult>('query', attempts);
  const upload = pendingRequests<DocumentRecord>('upload', attempts);
  const rebuild = pendingRequests<{ status: string; chunks_reembedded: number }>('rebuild', attempts);
  const remove = pendingRequests<void>('delete', attempts);
  const healthMock = vi.spyOn(api, 'health').mockResolvedValue(health);
  const documentsMock = vi.spyOn(api, 'documents').mockResolvedValue([document]);
  vi.spyOn(api, 'query').mockImplementation(query.start);
  vi.spyOn(api, 'upload').mockImplementation(upload.start);
  vi.spyOn(api, 'rebuild').mockImplementation(rebuild.start);
  vi.spyOn(api, 'remove').mockImplementation(remove.start);
  const preview = vi.spyOn(api, 'chunkPreview').mockResolvedValue({
    filename: 'preview.md', strategy: 'paragraph', max_chars: 800, overlap: 120,
    chunk_count: 1, chunks: [{ index: 0, text: '独立预览文本', page_number: null }],
  });
  const { container } = render(<App />);
  const deleteButton = await screen.findByRole('button', { name: '删除 notes.md' });
  const composer = screen.getByRole('textbox', { name: '输入问题' });
  const rebuildButton = screen.getByRole('button', { name: '重建索引' });
  const shell = container.firstElementChild!;
  fireEvent.change(composer, { target: { value: '待发送的问题' } });
  const trigger = (operation: Operation) => {
    if (operation === 'query') fireEvent.keyDown(composer, { key: 'Enter' });
    if (operation === 'upload') fireEvent.drop(shell, { dataTransfer: { files: [new File(['new notes'], 'new.md')] } });
    if (operation === 'rebuild') fireEvent.click(rebuildButton);
    if (operation === 'delete') fireEvent.click(deleteButton);
  };
  const finish = (operation: Operation, failure = false) => {
    if (failure) {
      ({ query, upload, rebuild, delete: remove }[operation]).requests.at(-1)!.reject(
        new ApiError('操作未完成，请重试。', 'PROVIDER_UNAVAILABLE', 502, `${operation}-failure`),
      );
    } else {
      if (operation === 'query') query.requests.at(-1)!.resolve({ answer: '查询完成', sources: [], debug: null });
      if (operation === 'upload') upload.requests.at(-1)!.resolve(document);
      if (operation === 'rebuild') rebuild.requests.at(-1)!.resolve({ status: 'ok', chunks_reembedded: 1 });
      if (operation === 'delete') remove.requests.at(-1)!.resolve();
    }
  };
  return { attempts, trigger, finish, composer, shell, healthMock, documentsMock, preview };
}

describe('Workspace operation coordination', () => {
  const pairs = operations.flatMap((first) => operations.map((second) => [first, second] as const));
  it.each(pairs)('keeps %s exclusive against %s before the UI updates', async (first, second) => {
    const state = await workspace();
    act(() => { state.trigger(first); state.trigger(second); });
    expect(state.attempts).toEqual([first]);
    await act(async () => { state.finish(first); });
    await waitFor(() => expect(screen.getByLabelText('上传学习资料')).toBeEnabled());
  });

  it.each(pairs)('keeps %s exclusive against %s while awaiting the response', async (first, second) => {
    const state = await workspace();
    act(() => { state.trigger(first); });
    act(() => { state.trigger(second); });
    expect(state.attempts).toEqual([first]);
    if (first === 'query') {
      expect(screen.queryByRole('button', { name: '发送问题' })).not.toBeInTheDocument();
      expect(screen.getByRole('button', { name: '停止回答' })).toBeEnabled();
      expect(screen.queryByRole('button', { name: /解释概念/ })).not.toBeInTheDocument();
    } else {
      expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
      expect(screen.getByRole('button', { name: /解释概念/ })).toBeDisabled();
    }
    expect(screen.getByLabelText('上传学习资料')).toBeDisabled();
    expect(screen.getByRole('button', { name: '添加' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '添加更多资料' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '删除 notes.md' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '模型设置' })).toBeDisabled();
    expect(screen.getByRole('button', { name: first === 'rebuild' ? '正在重建…' : '重建索引' })).toBeDisabled();
    fireEvent.dragOver(state.shell);
    expect(screen.queryByText('松开鼠标，加入学习资料')).not.toBeInTheDocument();
    await act(async () => { state.finish(first); });
    await waitFor(() => expect(screen.getByLabelText('上传学习资料')).toBeEnabled());
  });

  it.each(operations)('releases %s after failure and permits an explicit retry', async (operation) => {
    const state = await workspace();
    act(() => { state.trigger(operation); });
    await act(async () => { state.finish(operation, true); });
    expect(screen.getByRole('alert')).toHaveTextContent(`${operation}-failure`);
    expect(state.composer).toHaveValue(operation === 'query' ? '' : '待发送的问题');
    if (operation === 'query') expect(screen.getByRole('article')).toHaveTextContent('待发送的问题');
    expect(screen.getByLabelText('上传学习资料')).toBeEnabled();
    act(() => {
      if (operation === 'query') fireEvent.click(screen.getByRole('button', { name: '重新生成' }));
      else state.trigger(operation);
    });
    expect(state.attempts).toEqual([operation, operation]);
    await act(async () => { state.finish(operation); });
    await waitFor(() => expect(screen.getByLabelText('上传学习资料')).toBeEnabled());
  });

  it.each(['upload', 'rebuild', 'delete'] as const)('keeps %s exclusive until its workspace refresh completes', async (operation) => {
    const state = await workspace();
    const pendingHealth = deferred<Health>();
    const pendingDocuments = deferred<DocumentRecord[]>();
    state.healthMock.mockReturnValueOnce(pendingHealth.promise);
    state.documentsMock.mockReturnValueOnce(pendingDocuments.promise);
    act(() => { state.trigger(operation); });
    await act(async () => { state.finish(operation); });
    expect(state.healthMock).toHaveBeenCalledTimes(2);
    for (const other of operations) act(() => { state.trigger(other); });
    expect(state.attempts).toEqual([operation]);
    expect(screen.getByLabelText('上传学习资料')).toBeDisabled();
    await act(async () => { pendingHealth.resolve(health); });
    expect(screen.getByLabelText('上传学习资料')).toBeDisabled();
    await act(async () => { pendingDocuments.resolve([document]); });
    await waitFor(() => expect(screen.getByLabelText('上传学习资料')).toBeEnabled());
    act(() => { state.trigger('query'); });
    expect(state.attempts).toEqual([operation, 'query']);
    await act(async () => { state.finish('query'); });
  });

  it.each(operations)('allows editing the next question and independently previewing chunks during %s', async (operation) => {
    const state = await workspace();
    act(() => { state.trigger(operation); });
    fireEvent.change(state.composer, { target: { value: '继续编辑的新问题' } });
    fireEvent.click(screen.getByRole('button', { name: '切分实验' }));
    fireEvent.change(screen.getByLabelText('选择切分实验文件'), { target: { files: [new File(['preview'], 'preview.md')] } });
    expect(await screen.findByText('独立预览文本')).toBeInTheDocument();
    expect(state.preview).toHaveBeenCalledOnce();
    expect(state.attempts).toEqual([operation]);
    await act(async () => { state.finish(operation); });
    expect(state.composer).toHaveValue('继续编辑的新问题');
  });
});
