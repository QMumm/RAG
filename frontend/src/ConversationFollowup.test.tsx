import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, type QueryResult } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function result(question: string): QueryResult {
  return {
    answer: `${question}的有依据回答 [1]`,
    sources: [{ chunk_id: question, document_id: 'book', filename: '资料.md', page_number: null, text: '当前资料依据', score: 0.8 }],
    debug: {
      stages: { bm25: [], vector: [], rrf: [], rerank: [] }, rerank_enabled: false,
      timings_ms: { bm25: 1, vector: 1, rrf: 1, rerank: 0, generation: 1, total: 4 },
      candidate_counts: { bm25: 0, vector: 0, rrf: 0, rerank: 0, final: 1 },
      ...(question === '它是什么意思？' ? { query_context: { retrieval_question: 'RRF 排名融合是什么意思？', history_turns: 1 } } : {}),
    },
  };
}

async function workspace() {
  const user = userEvent.setup();
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 2, chunks: 2, indexed_vectors: 2, embedding_model: 'test' });
  vi.spyOn(api, 'documents').mockResolvedValue(['book', 'other'].map((id) => ({ document_id: id, filename: id === 'book' ? '资料.md' : '其他.md', size_bytes: 100, chunk_count: 1, created_at: '2026-12-07T00:00:00Z' })));
  const query = vi.spyOn(api, 'query').mockImplementation(async (question) => result(question));
  let view = render(<App />);
  await screen.findByText('服务已连接');
  const ask = async (question: string, complete = true) => {
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: question } });
    await user.click(screen.getByRole('button', { name: '发送问题' }));
    if (complete) await screen.findByText(`${question}的有依据回答`, { exact: false });
  };
  const reload = async () => {
    act(() => { fireEvent(window, new Event('pagehide')); });
    view.unmount();
    view = render(<App />);
    await screen.findByText('服务已连接');
  };
  return { user, query, ask, reload };
}

describe('Follow-up questions', () => {
  it('sends complete previous text for a follow-up and exposes the actual retrieval question', async () => {
    const { user, query, ask } = await workspace();
    await ask('什么是 RRF？');
    expect(query.mock.calls[0]).toHaveLength(3);
    expect(screen.getByText('将结合前 1 轮问答理解问题')).toBeInTheDocument();
    await ask('它是什么意思？');
    expect(query.mock.calls[1][3]).toEqual([{ question: '什么是 RRF？', answer: result('什么是 RRF？').answer }]);
    const round = screen.getAllByRole('article')[1];
    await user.click(within(round).getByRole('button', { name: '查看这条回答的检索链路' }));
    const inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    await user.click(within(inspector).getByText('本次检索问题'));
    expect(within(inspector).getByText('RRF 排名融合是什么意思？')).toBeVisible();
    expect(within(inspector).getByLabelText('当前检查的问题')).toHaveTextContent('它是什么意思？');
  });

  it('retries the saved context without including later rounds or clearing a newer draft', async () => {
    const { user, query, ask } = await workspace();
    await ask('前置主题');
    query.mockRejectedValueOnce(new Error('retryable failure'));
    await ask('需要重试的追问', false);
    await screen.findByText('回答未完成，请重试。');
    const originalHistory = query.mock.calls[1][3];
    await ask('后来的主题');
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '后续草稿' } });
    await user.click(within(screen.getAllByRole('article')[1]).getByRole('button', { name: '重新生成' }));
    expect(query.mock.calls[3][3]).toEqual(originalHistory);
    expect(query.mock.calls[3][3]).toHaveLength(1);
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('后续草稿');
  });

  it('starts fresh at a scope change and does not recover an older topic by returning to its scope', async () => {
    const { user, query, ask } = await workspace();
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 资料.md' }));
    await ask('A 范围主题');
    await user.click(screen.getByRole('button', { name: '使用全部资料' }));
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 其他.md' }));
    expect(screen.queryByText(/将结合前/)).not.toBeInTheDocument();
    await ask('B 范围主题');
    await user.click(screen.getByRole('button', { name: '使用全部资料' }));
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 资料.md' }));
    await ask('回到 A 的问题');
    expect(query.mock.calls.every((call) => call.length === 3)).toBe(true);
  });

  it('restores a stopped follow-up with its history snapshot and still ignores a late canceled answer', async () => {
    const { user, query, ask, reload } = await workspace();
    await ask('刷新前主题');
    let resolve!: (value: QueryResult) => void;
    query.mockReturnValueOnce(new Promise((yes) => { resolve = yes; }));
    await ask('刷新时的追问', false);
    const history = query.mock.calls[1][3];
    await reload();
    expect(query.mock.calls[1][2]?.aborted).toBe(true);
    await act(async () => { resolve(result('不应出现的迟到回答')); });
    expect(screen.queryByText(/不应出现的迟到回答/)).not.toBeInTheDocument();
    await user.click(within(screen.getAllByRole('article')[1]).getByRole('button', { name: '重新生成' }));
    expect(query.mock.calls[2][3]).toEqual(history);
    await screen.findByText('刷新时的追问的有依据回答', { exact: false });
    await user.click(screen.getByRole('button', { name: '新建对话' }));
    await ask('新对话问题');
    expect(query.mock.calls[3]).toHaveLength(3);
  });

  it('warns when the latest answer exceeds history budget instead of sending an unrelated older round', async () => {
    const { query, ask } = await workspace();
    query.mockResolvedValueOnce({ ...result('长回答'), answer: '长'.repeat(8001) });
    await ask('长回答', false);
    await screen.findByText('前文较长，请在问题中写明主题。');
    await ask('写明主题后的问题');
    expect(query.mock.calls[1]).toHaveLength(3);
  });

  it('does not revive an older topic after the latest completed answer has no sources', async () => {
    const { query, ask } = await workspace();
    await ask('BM25 的用途');
    query.mockResolvedValueOnce({ answer: '当前资料没有量子纠错的依据。', sources: [] });
    await ask('什么是量子纠错？', false);
    await screen.findByText('当前资料没有量子纠错的依据。');
    expect(screen.getByText('上一轮没有可用资料，请在问题中写明主题。')).toBeInTheDocument();
    expect(screen.queryByText(/将结合前/)).not.toBeInTheDocument();
    await ask('它的用途是什么？');
    expect(query.mock.calls[2]).toHaveLength(3);
    expect(screen.queryByText('上一轮没有可用资料，请在问题中写明主题。')).not.toBeInTheDocument();
    expect(screen.getByText('将结合前 1 轮问答理解问题')).toBeInTheDocument();
  });
});
