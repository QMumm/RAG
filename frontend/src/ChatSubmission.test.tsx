import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, ApiError, type QueryResult } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

async function workspace(empty = false) {
  vi.spyOn(api, 'health').mockResolvedValue({
    status: 'ok', documents: empty ? 0 : 1, chunks: empty ? 0 : 3,
    indexed_vectors: empty ? 0 : 3, embedding_model: 'local:test',
  });
  vi.spyOn(api, 'documents').mockResolvedValue(empty ? [] : [{
    document_id: 'book', filename: 'book.pdf', size_bytes: 100, chunk_count: 3,
    created_at: '2026-12-07T00:00:00Z',
  }]);
  const pending = deferred<QueryResult>();
  const query = vi.spyOn(api, 'query').mockReturnValueOnce(pending.promise);
  render(<App />);
  if (empty) await screen.findByText('服务已连接');
  else await screen.findByRole('button', { name: '删除 book.pdf' });
  const composer = screen.getByRole('textbox', { name: '输入问题' });
  return { pending, query, composer };
}

const answer = (text: string): QueryResult => ({ answer: text, sources: [], debug: null });

describe('Immediate chat submission feedback', () => {
  it('posts the user message and assistant pending state before the query completes', async () => {
    const { query, composer, pending } = await workspace();
    fireEvent.change(composer, { target: { value: '监督学习是什么意思？' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(query.mock.calls[0].slice(0, 2)).toEqual(['监督学习是什么意思？', undefined]);
    expect(query.mock.calls[0][2]?.aborted).toBe(false);
    expect(composer).toHaveValue('');
    const entry = screen.getByRole('article');
    expect(within(entry).getByText('监督学习是什么意思？')).toBeInTheDocument();
    expect(within(entry).getByRole('status')).toHaveTextContent(/检索|思考/);
    expect(screen.queryByText('选择问题模板')).not.toBeInTheDocument();
    await act(async () => { pending.resolve(answer('监督学习使用带标签的样本。')); });
  });

  it('replaces the pending reply without duplicating the question or erasing the next draft', async () => {
    const { composer, pending } = await workspace();
    fireEvent.change(composer, { target: { value: '比较监督学习和无监督学习。' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    fireEvent.change(composer, { target: { value: '我还想了解强化学习。' } });
    await act(async () => { pending.resolve(answer('两者的区别在于是否使用标签。')); });

    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(screen.getAllByText('比较监督学习和无监督学习。')).toHaveLength(1);
    expect(screen.getByText('两者的区别在于是否使用标签。')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '停止回答' })).not.toBeInTheDocument();
    expect(composer).toHaveValue('我还想了解强化学习。');
  });

  it('keeps a failed question and retries that reply without losing a newer draft', async () => {
    const { composer, pending, query } = await workspace();
    fireEvent.change(composer, { target: { value: '什么是非局部泛化？' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    fireEvent.change(composer, { target: { value: '下一条问题的草稿' } });
    await act(async () => {
      pending.reject(new ApiError('模型暂时不可用', 'PROVIDER_UNAVAILABLE', 502, 'failed-answer'));
    });

    const entry = screen.getByRole('article');
    expect(within(entry).getByText('什么是非局部泛化？')).toBeInTheDocument();
    expect(within(entry).getByText('回答未完成，请重试。')).toBeInTheDocument();
    expect(composer).toHaveValue('下一条问题的草稿');
    const retry = deferred<QueryResult>();
    query.mockReturnValueOnce(retry.promise);
    await userEvent.click(within(entry).getByRole('button', { name: '重新生成' }));

    expect(query.mock.calls[1].slice(0, 2)).toEqual(['什么是非局部泛化？', undefined]);
    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(within(entry).getByRole('status')).toHaveTextContent(/检索|思考/);
    expect(composer).toHaveValue('下一条问题的草稿');
    await act(async () => { retry.resolve(answer('它需要对数据生成分布作出适当假设。')); });
    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(within(entry).getByText('它需要对数据生成分布作出适当假设。')).toBeInTheDocument();
    expect(within(entry).queryByText('回答未完成，请重试。')).not.toBeInTheDocument();
    expect(composer).toHaveValue('下一条问题的草稿');
  });

  it.each(['success', 'failure'] as const)('ignores an old query %s after a new conversation starts', async (outcome) => {
    const { composer, pending, query } = await workspace();
    fireEvent.change(composer, { target: { value: '旧对话的问题' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(query.mock.calls[0][2]?.aborted).toBe(false);
    await userEvent.click(screen.getByRole('button', { name: '新建对话' }));
    expect(query.mock.calls[0][2]?.aborted).toBe(true);
    expect(screen.queryByText('旧对话的问题')).not.toBeInTheDocument();

    const next = deferred<QueryResult>();
    query.mockReturnValueOnce(next.promise);
    fireEvent.change(composer, { target: { value: '新对话的问题' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    await act(async () => {
      if (outcome === 'success') pending.resolve(answer('旧回答不能显示'));
      else pending.reject(new ApiError('旧请求的错误', 'PROVIDER_UNAVAILABLE', 502, 'obsolete'));
    });

    expect(screen.queryByText('旧回答不能显示')).not.toBeInTheDocument();
    expect(screen.queryByText('旧请求的错误')).not.toBeInTheDocument();
    expect(screen.queryByText(/obsolete/)).not.toBeInTheDocument();
    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(screen.getByRole('status')).toHaveTextContent(/检索|思考/);
    await act(async () => { next.resolve(answer('新对话的回答')); });
    expect(screen.getByText('新对话的回答')).toBeInTheDocument();
    expect(composer).toHaveValue('');
  });

  it('posts an empty-library teaching example while preserving an unrelated draft', async () => {
    const { composer, pending, query } = await workspace(true);
    fireEvent.change(composer, { target: { value: '我写了一半的问题' } });
    await userEvent.click(screen.getByRole('button', { name: /RAG 的两个阶段是什么/ }));
    const entry = screen.getByRole('article');
    expect(within(entry).getByText('RAG 的两个阶段是什么？')).toBeInTheDocument();
    expect(within(entry).getByRole('status')).toHaveTextContent(/检索|思考/);
    expect(composer).toHaveValue('我写了一半的问题');
    expect(query.mock.calls[0][0]).toBe('RAG 的两个阶段是什么？');
    await act(async () => { pending.resolve(answer('先索引，后查询。')); });
    expect(composer).toHaveValue('我写了一半的问题');
  });

  it.each(['success', 'failure'] as const)('stops waiting immediately and ignores a late old %s during the next query', async (outcome) => {
    const { composer, pending, query } = await workspace();
    fireEvent.change(composer, { target: { value: '这个问题暂时不问了' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    const oldEntry = screen.getByRole('article');
    expect(query.mock.calls[0][2]?.aborted).toBe(false);
    await userEvent.click(screen.getByRole('button', { name: '停止回答' }));
    expect(query.mock.calls[0][2]?.aborted).toBe(true);
    expect(screen.queryByRole('button', { name: '停止回答' })).not.toBeInTheDocument();
    expect(within(oldEntry).getByRole('button', { name: '重新生成' })).toBeEnabled();

    const next = deferred<QueryResult>();
    query.mockReturnValueOnce(next.promise);
    fireEvent.change(composer, { target: { value: '新的具体问题' } });
    expect(screen.getByRole('button', { name: '发送问题' })).toBeEnabled();
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(query).toHaveBeenCalledTimes(2);
    await act(async () => {
      if (outcome === 'success') pending.resolve(answer('已经停止的旧回答'));
      else pending.reject(new ApiError('已经停止的旧错误', 'PROVIDER_UNAVAILABLE', 502, 'stopped'));
    });
    expect(screen.queryByText('已经停止的旧回答')).not.toBeInTheDocument();
    expect(screen.queryByText('已经停止的旧错误')).not.toBeInTheDocument();
    expect(screen.queryByText(/stopped/)).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(/检索|思考/);
    await act(async () => { next.resolve(answer('新的问题已回答')); });
    expect(screen.getByText('新的问题已回答')).toBeInTheDocument();
  });

  it('returns a pending question to the focused composer for editing and ignores its late result', async () => {
    const { composer, pending, query } = await workspace();
    fireEvent.change(composer, { target: { value: '请解释池化' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(query.mock.calls[0][2]?.aborted).toBe(false);
    await userEvent.click(screen.getByRole('button', { name: '修改问题' }));
    expect(query.mock.calls[0][2]?.aborted).toBe(true);
    expect(composer).toHaveValue('请解释池化');
    expect(composer).toHaveFocus();
    expect(screen.queryByRole('button', { name: '停止回答' })).not.toBeInTheDocument();

    const next = deferred<QueryResult>();
    query.mockReturnValueOnce(next.promise);
    fireEvent.change(composer, { target: { value: '池化会在什么条件下丢失空间信息？' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    await act(async () => { pending.resolve(answer('未修改时的问题答案')); });
    expect(screen.queryByText('未修改时的问题答案')).not.toBeInTheDocument();
    await act(async () => { next.resolve(answer('需要精确空间信息时应审慎使用池化。')); });
    expect(screen.getByText('需要精确空间信息时应审慎使用池化。')).toBeInTheDocument();
    expect(query.mock.calls[1][0]).toBe('池化会在什么条件下丢失空间信息？');
  });

  it('preserves a new draft when bringing an earlier question back for editing', async () => {
    const { composer, pending, query } = await workspace();
    fireEvent.change(composer, { target: { value: '请解释梯度下降' } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    fireEvent.change(composer, { target: { value: '这是另一个尚未发出的草稿' } });
    await userEvent.click(screen.getByRole('button', { name: '修改问题' }));
    expect(query.mock.calls[0][2]?.aborted).toBe(true);
    expect(composer).toHaveFocus();
    const input = composer as HTMLTextAreaElement;
    expect(input.value).toContain('这是另一个尚未发出的草稿');
    expect(input.value).toContain('请解释梯度下降');
    expect(input.value.slice(input.selectionStart, input.selectionEnd)).toBe('请解释梯度下降');
    await act(async () => { pending.resolve(answer('已取消问题的迟到回答')); });
    expect(screen.queryByText('已取消问题的迟到回答')).not.toBeInTheDocument();
    expect(input.value).toContain('这是另一个尚未发出的草稿');
  });

  it('switches accessible icon controls in the composer without sending a draft during generation', async () => {
    const { composer, query, pending } = await workspace();
    const form = composer.closest('form')!;
    const send = within(form).getByRole('button', { name: '发送问题' });
    const actionSlot = send.parentElement;
    expect(send.textContent?.trim()).toBe('');
    expect(send).toHaveAttribute('title', '发送问题');
    expect(send.querySelector('svg')).not.toBeNull();

    fireEvent.change(composer, { target: { value: '请解释学习率' } });
    await userEvent.click(send);
    expect(within(form).queryByRole('button', { name: '发送问题' })).not.toBeInTheDocument();
    const stop = within(form).getByRole('button', { name: '停止回答' });
    expect(stop.parentElement).toBe(actionSlot);
    expect(stop).toHaveAttribute('type', 'button');
    expect(stop).toHaveAttribute('title', '停止回答');
    expect(stop).toBeEnabled();
    expect(stop.textContent?.trim()).toBe('');
    expect(stop.querySelector('svg')).not.toBeNull();
    expect(composer).toHaveValue('');
    const edit = screen.getByRole('button', { name: '修改问题' });
    expect(edit.textContent?.trim()).toBe('');
    expect(edit).toHaveAttribute('title', '修改问题');
    expect(edit.querySelector('svg')).not.toBeNull();

    fireEvent.change(composer, { target: { value: '尚未发送的新问题' } });
    fireEvent.keyDown(composer, { key: 'Enter' });
    fireEvent.submit(form);
    expect(query).toHaveBeenCalledTimes(1);
    expect(composer).toHaveValue('尚未发送的新问题');
    await userEvent.click(stop);
    expect(query).toHaveBeenCalledTimes(1);
    expect(query.mock.calls[0][2]?.aborted).toBe(true);
    const restoredSend = within(form).getByRole('button', { name: '发送问题' });
    expect(restoredSend.parentElement).toBe(actionSlot);
    expect(restoredSend.textContent?.trim()).toBe('');
    expect(restoredSend).toBeEnabled();
    expect(composer).toHaveValue('尚未发送的新问题');
    const retry = screen.getByRole('button', { name: '重新生成' });
    expect(retry.textContent?.trim()).toBe('');
    expect(retry).toHaveAttribute('title', '重新生成');
    expect(retry.querySelector('svg')).not.toBeNull();
    await act(async () => { pending.resolve(answer('停止后的回答不会显示')); });
    expect(screen.queryByText('停止后的回答不会显示')).not.toBeInTheDocument();
  });
});
