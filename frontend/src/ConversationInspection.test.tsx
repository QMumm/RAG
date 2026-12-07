import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, ApiError, type QueryResult } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((yes) => { resolve = yes; });
  return { promise, resolve };
}

function result(label: string, total: number): QueryResult {
  return {
    answer: `${label}的回答`, sources: [],
    debug: {
      rerank_enabled: false,
      stages: {
        bm25: [], vector: [], rerank: [],
        rrf: [{ rank: 1, chunk_id: label, filename: 'book.md', page_number: null, text: `${label}的检索证据`, score: 0.03 }],
      },
      timings_ms: { bm25: 1, vector: 2, rrf: 1, rerank: 0, generation: total - 4, total },
      candidate_counts: { bm25: 0, vector: 0, rrf: 1, rerank: 0, final: 1 },
    },
  };
}

async function workspace() {
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'test' });
  vi.spyOn(api, 'documents').mockResolvedValue([{
    document_id: 'book', filename: 'book.md', size_bytes: 100, chunk_count: 1, created_at: '2026-12-07T00:00:00Z',
  }]);
  const query = vi.spyOn(api, 'query');
  const { container } = render(<App />);
  await screen.findByText('服务已连接');
  const composer = screen.getByRole('textbox', { name: '输入问题' });
  const ask = async (question: string) => {
    fireEvent.change(composer, { target: { value: question } });
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
  };
  return { ask, query, content: container.querySelector<HTMLDivElement>('.chat-content')! };
}

function browserScroll(content: HTMLDivElement, initialHeight: number) {
  let height = initialHeight;
  let top = 0;
  const viewport = 400;
  Object.defineProperties(content, {
    scrollHeight: { configurable: true, get: () => height },
    clientHeight: { configurable: true, get: () => viewport },
    scrollTop: {
      configurable: true,
      get: () => top,
      set: (value: number) => { top = Math.max(0, Math.min(value, height - viewport)); },
    },
  });
  return {
    growTo(nextHeight: number) { height = nextHeight; },
    scrollTo(nextTop: number) { content.scrollTop = nextTop; fireEvent.scroll(content); },
    expectAtBottom() { expect(content.scrollTop + content.clientHeight).toBe(content.scrollHeight); },
  };
}

describe('Conversation inspection and resumed following', () => {
  it('inspects an earlier retry and then switches to the next newly submitted question', async () => {
    const { ask, query } = await workspace();
    query.mockRejectedValueOnce(new ApiError('暂时不可用', 'PROVIDER_UNAVAILABLE', 502));
    await ask('首轮问题');
    query.mockResolvedValueOnce(result('第二轮', 22));
    await ask('第二轮问题');
    await userEvent.click(screen.getByRole('button', { name: '检索链路' }));
    let inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByText('第二轮的检索证据')).toBeInTheDocument();
    expect(within(inspector).getByText('22.0 ms')).toBeInTheDocument();
    await userEvent.click(within(inspector).getByRole('button', { name: '关闭检索链路' }));

    const retry = deferred<QueryResult>();
    query.mockReturnValueOnce(retry.promise);
    const first = screen.getByText('首轮问题').closest('article')!;
    await userEvent.click(within(first).getByRole('button', { name: '重新生成' }));
    await userEvent.click(screen.getByRole('button', { name: '检索链路' }));
    inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByText('正在检索并生成回答')).toBeInTheDocument();
    expect(within(inspector).queryByText('第二轮的检索证据')).not.toBeInTheDocument();
    await act(async () => { retry.resolve(result('首轮重试', 33)); });
    expect(within(inspector).getByText('首轮重试的检索证据')).toBeInTheDocument();
    expect(within(inspector).getByText('33.0 ms')).toBeInTheDocument();
    expect(screen.getAllByRole('article').map((entry) => entry.querySelector('.question-row p')?.textContent)).toEqual(['首轮问题', '第二轮问题']);
    await userEvent.click(within(inspector).getByRole('button', { name: '关闭检索链路' }));

    query.mockResolvedValueOnce(result('第三轮', 44));
    await ask('第三轮问题');
    await userEvent.click(screen.getByRole('button', { name: '检索链路' }));
    inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByText('第三轮的检索证据')).toBeInTheDocument();
    expect(within(inspector).getByText('44.0 ms')).toBeInTheDocument();
    expect(within(inspector).queryByText('首轮重试的检索证据')).not.toBeInTheDocument();
  });

  it('resumes following after a reader manually returns to the bottom before a longer answer arrives', async () => {
    const { ask, query, content } = await workspace();
    const scroll = browserScroll(content, 1200);
    query.mockResolvedValueOnce(result('首轮', 11));
    await ask('首轮问题');
    scroll.expectAtBottom();
    const pending = deferred<QueryResult>();
    query.mockReturnValueOnce(pending.promise);
    await ask('等待长回答');
    scroll.scrollTo(150);
    expect(screen.getByRole('button', { name: '回到最新消息' })).toBeInTheDocument();
    scroll.scrollTo(content.scrollHeight - content.clientHeight);
    expect(screen.queryByRole('button', { name: '回到最新消息' })).not.toBeInTheDocument();

    scroll.growTo(2400);
    await act(async () => { pending.resolve({ answer: '长回答中的说明。\n'.repeat(40), sources: [], debug: null }); });
    scroll.expectAtBottom();
    expect(screen.queryByRole('button', { name: '回到最新消息' })).not.toBeInTheDocument();
  });
});
