import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, ApiError, type QueryResult } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const answer = (text: string): QueryResult => ({ answer: text, sources: [], debug: null });

async function workspace() {
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'test' });
  vi.spyOn(api, 'documents').mockResolvedValue([{
    document_id: 'book', filename: 'book.md', size_bytes: 100, chunk_count: 1, created_at: '2026-12-07T00:00:00Z',
  }]);
  const query = vi.spyOn(api, 'query').mockImplementation(async (question) => answer(`回答：${question}`));
  const { container } = render(<App />);
  await screen.findByText('服务已连接');
  const composer = screen.getByRole('textbox', { name: '输入问题' });
  const content = container.querySelector<HTMLDivElement>('.chat-content')!;
  const ask = async (question: string) => {
    fireEvent.change(composer, { target: { value: question } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
  };
  return { query, composer, content, ask };
}

function setScrollMetrics(content: HTMLDivElement) {
  let top = content.scrollTop;
  Object.defineProperties(content, {
    scrollHeight: { configurable: true, value: 1600 },
    clientHeight: { configurable: true, value: 400 },
    scrollTop: {
      configurable: true, get: () => top,
      set: (value: number) => { top = Math.max(0, Math.min(value, 1200)); },
    },
  });
}

describe('Conversation history and reading position', () => {
  it('keeps all eight rounds in chronological order', async () => {
    const { ask } = await workspace();
    for (let i = 1; i <= 8; i += 1) await ask(`问题 ${i}`);
    const entries = screen.getAllByRole('article');
    expect(entries).toHaveLength(8);
    entries.forEach((entry, index) => {
      expect(within(entry).getByText(`问题 ${index + 1}`)).toBeInTheDocument();
      expect(within(entry).getByText(`回答：问题 ${index + 1}`)).toBeInTheDocument();
    });
  });

  it('retries an earlier failed question in place and preserves a newer draft', async () => {
    const { query, composer, ask } = await workspace();
    query.mockRejectedValueOnce(new ApiError('暂时不可用', 'PROVIDER_UNAVAILABLE', 502));
    await ask('首轮问题');
    await ask('第二轮问题');
    fireEvent.change(composer, { target: { value: '第三轮草稿' } });
    const firstEntry = screen.getByText('首轮问题').closest('article')!;
    await userEvent.click(within(firstEntry).getByRole('button', { name: '重新生成' }));
    const entries = screen.getAllByRole('article');
    expect(entries).toHaveLength(2);
    expect(within(entries[0]).getByText('回答：首轮问题')).toBeInTheDocument();
    expect(within(entries[1]).getByText('回答：第二轮问题')).toBeInTheDocument();
    expect(composer).toHaveValue('第三轮草稿');
  });

  it('follows new answers at the bottom and lets the reader return to the latest reply', async () => {
    const { ask, content } = await workspace();
    setScrollMetrics(content);
    await ask('首轮问题');
    expect(content.scrollTop).toBe(1200);
    content.scrollTop = 200;
    fireEvent.scroll(content);
    const jump = screen.getByRole('button', { name: '回到最新消息' });
    await userEvent.click(jump);
    expect(content.scrollTop).toBe(1200);
    expect(screen.queryByRole('button', { name: '回到最新消息' })).not.toBeInTheDocument();
  });

  it('keeps an earlier source open when a later answer arrives', async () => {
    const { ask, query } = await workspace();
    query.mockResolvedValueOnce({
      ...answer('带来源的回答'),
      sources: [{ chunk_id: 'source-1', document_id: 'book', filename: 'book.md', page_number: null, text: '正在核对的原文依据', score: 0.8 }],
    });
    await ask('带来源的问题');
    let resolve!: (value: QueryResult) => void;
    query.mockReturnValueOnce(new Promise<QueryResult>((yes) => { resolve = yes; }));
    await ask('后续问题');
    const source = screen.getByRole('button', { name: /book.md.*文本片段/ });
    await userEvent.click(source);
    expect(screen.getByText('正在核对的原文依据')).toBeInTheDocument();
    await act(async () => { resolve(answer('后续回答')); });
    expect(source).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('正在核对的原文依据')).toBeInTheDocument();
  });

  it.each(['success', 'failure'] as const)('preserves reading position and focus on delayed %s', async (outcome) => {
    const { ask, query, content } = await workspace();
    await ask('已完成的问题');
    let resolve!: (value: QueryResult) => void;
    let reject!: (reason: unknown) => void;
    query.mockReturnValueOnce(new Promise<QueryResult>((yes, no) => { resolve = yes; reject = no; }));
    await ask('等待中的问题');
    setScrollMetrics(content);
    content.scrollTop = 200;
    fireEvent.scroll(content);
    const readingControl = screen.getByRole('button', { name: '刷新工作区' });
    readingControl.focus();
    await act(async () => {
      if (outcome === 'success') resolve(answer('等待后的回答'));
      else reject(new ApiError('生成失败', 'PROVIDER_UNAVAILABLE', 502));
    });
    expect(content.scrollTop).toBe(200);
    expect(readingControl).toHaveFocus();
    expect(screen.getByRole('button', { name: '回到最新消息' })).toBeInTheDocument();
  });

  it('pauses following while checking a historical citation and preserves its focus when the next answer arrives', async () => {
    const { ask, query, composer, content } = await workspace();
    query.mockResolvedValueOnce({
      answer: '历史依据 [1]。',
      sources: [{ chunk_id: 'source-1', document_id: 'book', filename: 'book.md', page_number: 3, text: '正在核对的历史原文', score: 0.8 }],
    });
    await ask('历史问题');
    let resolve!: (value: QueryResult) => void;
    query.mockReturnValueOnce(new Promise<QueryResult>((yes) => { resolve = yes; }));
    await ask('后续问题');
    fireEvent.change(composer, { target: { value: '核对时保留的草稿' } });
    setScrollMetrics(content);
    content.scrollTop = 200;
    // Citation navigation must itself pause following, even before a scroll event fires.
    const citation = screen.getByRole('button', { name: '查看来源 1：book.md · 第 3 页' });
    await userEvent.click(citation);
    const source = screen.getByRole('button', { name: /01.*book.md.*文本片段/ });
    expect(source).toHaveFocus();
    await act(async () => { resolve(answer('后续回答')); });
    expect(content.scrollTop).toBe(200);
    expect(source).toHaveFocus();
    expect(source).toHaveAttribute('aria-expanded', 'true');
    expect(composer).toHaveValue('核对时保留的草稿');
    await userEvent.click(screen.getByRole('button', { name: '返回引用' }));
    expect(citation).toHaveFocus();
    expect(query).toHaveBeenCalledTimes(2);
  });
});
