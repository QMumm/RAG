import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, type DocumentRecord, type QueryResult } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const documents: DocumentRecord[] = [
  { document_id: 'notes', filename: '检索笔记.pdf', size_bytes: 1200, chunk_count: 3, created_at: '2026-12-07T00:00:00Z' },
  { document_id: 'models', filename: '模型配置.md', size_bytes: 300, chunk_count: 1, created_at: '2026-12-07T00:01:00Z' },
];

function answer(question: string): QueryResult {
  return {
    answer: `## ${question}的摘要\n\n保留 **Markdown** 与来源 [1]。\n\n\`\`\`python\n    print("<原文>")\n\`\`\``,
    sources: [{ chunk_id: question, document_id: 'notes', filename: '检索笔记.pdf', page_number: 2, page_end: 4, text: `${question}的完整来源原文`, score: 0.8 }],
    debug: {
      stages: { bm25: [], vector: [], rerank: [], rrf: [{ rank: 1, chunk_id: question, filename: '检索笔记.pdf', page_number: 2, text: `${question}的检索证据`, score: 0.03 }] },
      rerank_enabled: false,
      timings_ms: { bm25: 1, vector: 1, rrf: 1, rerank: 0, generation: 7, total: 10 },
      candidate_counts: { bm25: 0, vector: 0, rrf: 1, rerank: 0, final: 1 },
    },
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((yes) => { resolve = yes; });
  return { promise, resolve };
}

async function workspace() {
  const user = userEvent.setup();
  const documentRequest = vi.spyOn(api, 'documents').mockResolvedValue(documents);
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 2, chunks: 4, indexed_vectors: 4, embedding_model: 'test' });
  const query = vi.spyOn(api, 'query').mockImplementation(async (question) => answer(question));
  let view = render(<App />);
  await screen.findByRole('checkbox', { name: '提问时使用 检索笔记.pdf' });
  const ask = async (question: string) => {
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: question } });
    await user.click(screen.getByRole('button', { name: '发送问题' }));
  };
  const reload = async () => {
    act(() => { fireEvent(window, new Event('pagehide')); });
    view.unmount();
    view = render(<App />);
    await screen.findByText('服务已连接');
  };
  return { user, query, documentRequest, ask, reload };
}

describe('Current page conversation restoration', () => {
  it('restores complete rounds, exact answer formatting, sources, draft and the selected scope without another query', async () => {
    const { user, query, ask, reload } = await workspace();
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.pdf' }));
    await ask('第一轮');
    await ask('第二轮');
    const originalEntries = screen.getAllByRole('article');
    await user.click(within(originalEntries[0]).getByRole('button', { name: '查看这条回答的检索链路' }));
    await user.click(screen.getByRole('button', { name: '关闭检索链路' }));
    await user.click(screen.getByRole('button', { name: '使用全部资料' }));
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' }));
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '下一轮草稿\n保留换行和缩进' } });

    await reload();

    expect(query).toHaveBeenCalledTimes(2);
    const entries = screen.getAllByRole('article');
    expect(entries).toHaveLength(2);
    entries.forEach((entry, index) => {
      const question = index === 0 ? '第一轮' : '第二轮';
      expect(within(entry).getByText(question)).toBeInTheDocument();
      expect(within(entry).getByRole('heading', { name: `${question}的摘要` })).toBeInTheDocument();
      expect(entry.querySelector('pre > code')?.textContent).toBe('    print("<原文>")\n');
      expect(within(entry).getByText('提问范围：检索笔记.pdf')).toBeInTheDocument();
    });
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('下一轮草稿\n保留换行和缩进');
    expect(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' })).toBeChecked();
    expect(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.pdf' })).not.toBeChecked();
    const restoredCitation = within(entries[1]).getByRole('button', { name: '查看来源 1：检索笔记.pdf · 第 2–4 页' });
    await user.click(restoredCitation);
    expect(within(entries[1]).getByText('第二轮的完整来源原文')).toBeInTheDocument();
    await user.click(within(entries[1]).getByRole('button', { name: '返回引用' }));
    expect(restoredCitation).toHaveFocus();
    await user.click(screen.getByRole('button', { name: '检索链路' }));
    const inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByLabelText('当前检查的问题')).toHaveTextContent('第一轮');
    expect(query).toHaveBeenCalledTimes(2);
  });

  it('restores an interrupted request as stopped and only retries on request, ignoring its late response', async () => {
    const { user, query, ask, reload } = await workspace();
    const oldReply = deferred<QueryResult>();
    query.mockReturnValueOnce(oldReply.promise);
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.pdf' }));
    await ask('刷新时还在等待的问题');
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '等待期间的新草稿' } });
    await reload();

    expect(query).toHaveBeenCalledTimes(1);
    expect(query.mock.calls[0][2]?.aborted).toBe(true);
    const entry = screen.getByRole('article');
    expect(within(entry).getByText('刷新时还在等待的问题')).toBeInTheDocument();
    expect(within(entry).getByText('已停止回答。')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '停止回答' })).not.toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('等待期间的新草稿');
    await act(async () => { oldReply.resolve(answer('旧请求迟到的内容')); });
    expect(screen.queryByRole('heading', { name: '旧请求迟到的内容的摘要' })).not.toBeInTheDocument();
    expect(query).toHaveBeenCalledTimes(1);

    await user.click(within(entry).getByRole('button', { name: '重新生成' }));
    expect(query).toHaveBeenCalledTimes(2);
    expect(query.mock.calls[1].slice(0, 2)).toEqual(['刷新时还在等待的问题', ['notes']]);
    expect(within(entry).getByRole('heading', { name: '刷新时还在等待的问题的摘要' })).toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('等待期间的新草稿');
  });

  it('does not resurrect cleared questions or drafts after starting a new conversation and reloading', async () => {
    const { user, query, ask, reload } = await workspace();
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' }));
    await ask('清除前的问题');
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '清除前的草稿' } });
    act(() => { fireEvent(window, new Event('pagehide')); });
    await user.click(screen.getByRole('button', { name: '新建对话' }));
    await reload();

    expect(screen.queryByRole('article')).not.toBeInTheDocument();
    expect(screen.queryByText('清除前的问题')).not.toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('');
    expect(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' })).toBeChecked();
    expect(query).toHaveBeenCalledTimes(1);
  });

  it('preserves a deleted document scope until the reader explicitly chooses all documents', async () => {
    const { user, query, documentRequest, reload } = await workspace();
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.pdf' }));
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '不能扩大检索范围的问题' } });
    documentRequest.mockResolvedValue([documents[1]]);
    await reload();

    expect(await screen.findByText('所选资料已不存在，请重新选择提问范围。')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    fireEvent.keyDown(screen.getByRole('textbox', { name: '输入问题' }), { key: 'Enter' });
    expect(query).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: '使用全部资料' }));
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('不能扩大检索范围的问题');
    await user.click(screen.getByRole('button', { name: '发送问题' }));
    expect(query).toHaveBeenCalledTimes(1);
    expect(query.mock.calls[0].slice(0, 2)).toEqual(['不能扩大检索范围的问题', undefined]);
  });

  it('waits for the restored scope to be checked before accepting a click, Enter or form submission', async () => {
    const { user, query, documentRequest, reload } = await workspace();
    await user.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.pdf' }));
    fireEvent.change(screen.getByRole('textbox', { name: '输入问题' }), { target: { value: '等资料核对完成再发送' } });
    const documentList = deferred<DocumentRecord[]>();
    documentRequest.mockReturnValueOnce(documentList.promise);
    const reloading = reload();
    await screen.findByText('正在核对已选资料，请稍候。');

    expect(screen.queryByText('所选资料已不存在，请重新选择提问范围。')).not.toBeInTheDocument();
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    expect(composer).toHaveValue('等资料核对完成再发送');
    const send = screen.getByRole('button', { name: '发送问题' });
    expect(send).toBeDisabled();
    await user.click(send);
    fireEvent.keyDown(composer, { key: 'Enter' });
    fireEvent.submit(composer.closest('form')!);
    expect(query).not.toHaveBeenCalled();

    await act(async () => { documentList.resolve(documents); });
    await reloading;
    expect(screen.queryByText('正在核对已选资料，请稍候。')).not.toBeInTheDocument();
    expect(send).toBeEnabled();
    await user.click(send);
    expect(query).toHaveBeenCalledTimes(1);
    expect(query.mock.calls[0].slice(0, 2)).toEqual(['等资料核对完成再发送', ['notes']]);
  });

  it('continues enforcing immediate query exclusivity after restoration', async () => {
    const { user, query, ask, reload } = await workspace();
    await ask('已保存的问题');
    await reload();
    const pending = deferred<QueryResult>();
    query.mockReturnValueOnce(pending.promise);
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    fireEvent.change(composer, { target: { value: '恢复后的新问题' } });
    act(() => {
      fireEvent.keyDown(composer, { key: 'Enter' });
      fireEvent.keyDown(composer, { key: 'Enter' });
      fireEvent.submit(composer.closest('form')!);
    });
    expect(query).toHaveBeenCalledTimes(2);
    for (const checkbox of screen.getAllByRole('checkbox')) expect(checkbox).toBeDisabled();
    fireEvent.change(composer, { target: { value: '等待时的新草稿' } });
    await user.click(screen.getByRole('button', { name: '停止回答' }));
    expect(composer).toHaveValue('等待时的新草稿');
    await act(async () => { pending.resolve(answer('已停止的迟到回答')); });
    expect(screen.queryByRole('heading', { name: '已停止的迟到回答的摘要' })).not.toBeInTheDocument();
    expect(screen.getAllByRole('article')).toHaveLength(2);
  });
});
