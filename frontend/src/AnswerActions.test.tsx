import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, type QueryResult } from './api';
import { downloadConversation } from './conversationExport';

vi.mock('./conversationExport', () => ({ downloadConversation: vi.fn() }));
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.mocked(downloadConversation).mockReset(); });

function result(question: string): QueryResult {
  return {
    answer: `## ${question}\n\n原始 **Markdown**。\n\n\`\`\`python\n    print("<tag>")\n\`\`\``,
    sources: [{ chunk_id: question, document_id: 'book', filename: 'book.pdf', page_number: 2, page_end: 3, text: '来源原文', score: 0.8 }],
    debug: {
      stages: { bm25: [], vector: [], rerank: [], rrf: [{ rank: 1, chunk_id: question, filename: 'book.pdf', page_number: 2, text: `${question}的检索证据`, score: 0.03 }] },
      rerank_enabled: false,
      timings_ms: { bm25: 1, vector: 1, rrf: 1, rerank: 0, generation: 7, total: 10 },
      candidate_counts: { bm25: 0, vector: 0, rrf: 1, rerank: 0, final: 1 },
    },
  };
}

async function workspace() {
  const user = userEvent.setup();
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'test' });
  vi.spyOn(api, 'documents').mockResolvedValue([{ document_id: 'book', filename: 'book.pdf', size_bytes: 10, chunk_count: 1, created_at: '2026-12-07T00:00:00Z' }]);
  const query = vi.spyOn(api, 'query').mockImplementation(async (question) => result(question));
  render(<App />);
  await screen.findByText('服务已连接');
  const composer = screen.getByRole('textbox', { name: '输入问题' });
  const ask = async (question: string) => {
    fireEvent.change(composer, { target: { value: question } });
    await user.click(screen.getByRole('button', { name: '发送问题' }));
  };
  return { user, composer, query, ask };
}

describe('Answer reuse and historical inspection', () => {
  it('copies the original answer without changing the next draft or sources', async () => {
    const { user, ask, composer } = await workspace();
    const write = vi.spyOn(navigator.clipboard, 'writeText').mockResolvedValue();
    await ask('解释混合检索');
    fireEvent.change(composer, { target: { value: '保留我的下一条草稿' } });
    const entry = screen.getByRole('article');
    await user.click(within(entry).getByRole('button', { name: '复制回答' }));
    expect(write).toHaveBeenCalledWith(result('解释混合检索').answer);
    expect(within(entry).getByRole('status')).toHaveTextContent('已复制');
    expect(composer).toHaveValue('保留我的下一条草稿');
    expect(within(entry).getByRole('button', { name: /book.pdf.*第 2–3 页/ })).toHaveAttribute('aria-expanded', 'false');
  });

  it('exports the current snapshot while a reply is pending and resets the action for a new conversation', async () => {
    const { user, ask, query } = await workspace();
    const exportButton = screen.getByRole('button', { name: '导出对话' });
    expect(exportButton).toBeDisabled();
    await ask('第一轮');
    let resolve!: (value: QueryResult) => void;
    query.mockReturnValueOnce(new Promise<QueryResult>((yes) => { resolve = yes; }));
    await ask('第二轮');
    await user.click(exportButton);
    expect(downloadConversation).toHaveBeenCalledTimes(1);
    const entries = vi.mocked(downloadConversation).mock.calls[0][0];
    expect(entries.map((entry) => [entry.question, entry.status])).toEqual([['第一轮', 'complete'], ['第二轮', 'pending']]);
    expect(entries[0].result?.sources[0].page_end).toBe(3);
    expect(entries[1].result).toBeNull();
    await act(async () => { resolve(result('第二轮')); });
    expect(entries[1].result).toBeNull();
    await user.click(screen.getByRole('button', { name: '新建对话' }));
    expect(exportButton).toBeDisabled();
  });

  it('opens the selected historical answer and restores focus to its own trigger', async () => {
    const { user, ask, composer } = await workspace();
    await ask('早先的问题');
    await ask('最近的问题');
    fireEvent.change(composer, { target: { value: '尚未发送的草稿' } });
    const entries = screen.getAllByRole('article');
    const oldTrigger = within(entries[0]).getByRole('button', { name: '查看这条回答的检索链路' });
    await user.click(oldTrigger);
    let inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByLabelText('当前检查的问题')).toHaveTextContent('早先的问题');
    expect(within(inspector).getByText('早先的问题的检索证据')).toBeInTheDocument();
    expect(within(inspector).queryByText('最近的问题的检索证据')).not.toBeInTheDocument();
    await user.click(within(inspector).getByRole('button', { name: '关闭检索链路' }));
    expect(oldTrigger).toHaveFocus();
    expect(composer).toHaveValue('尚未发送的草稿');
    await user.click(within(entries[1]).getByRole('button', { name: '查看这条回答的检索链路' }));
    inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByText('最近的问题的检索证据')).toBeInTheDocument();
  });

  it('keeps the selected historical inspection open while a newer reply completes', async () => {
    const { user, ask, query } = await workspace();
    await ask('历史问题');
    let resolve!: (value: QueryResult) => void;
    query.mockReturnValueOnce(new Promise<QueryResult>((yes) => { resolve = yes; }));
    await ask('等待中的新问题');
    const oldTrigger = within(screen.getAllByRole('article')[0]).getByRole('button', { name: '查看这条回答的检索链路' });
    await user.click(oldTrigger);
    const inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    const stage = within(inspector).getByRole('button', { name: '关键词召回 BM25' });
    await user.click(stage);
    expect(stage).toHaveAttribute('aria-expanded', 'true');
    await act(async () => { resolve(result('等待中的新问题')); });
    expect(within(inspector).getByLabelText('当前检查的问题')).toHaveTextContent('历史问题');
    expect(stage).toHaveAttribute('aria-expanded', 'true');
    expect(within(inspector).getByText('历史问题的检索证据')).toBeInTheDocument();
  });
});
