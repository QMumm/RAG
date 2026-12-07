import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import type { DocumentRecord } from './api';

const initialDocuments: DocumentRecord[] = [
  { document_id: 'doc-a', filename: '检索笔记.md', size_bytes: 80, chunk_count: 2, created_at: '2026-12-06T08:00:00Z' },
  { document_id: 'doc-b', filename: '模型配置.md', size_bytes: 100, chunk_count: 3, created_at: '2026-12-06T08:01:00Z' },
];

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function response(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function workspace(options: { pending?: boolean; documents?: DocumentRecord[] } = {}) {
  let documents = [...(options.documents ?? initialDocuments)];
  const queries: { question: string; document_ids?: string[] }[] = [];
  const pendingQueries: ((result: Response) => void)[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = String(input);
    if (url === '/health') return response({
      status: 'ok', documents: documents.length, chunks: documents.length * 2,
      indexed_vectors: documents.length * 2, embedding_model: 'ollama:test',
    });
    if (url === '/api/v1/documents') return response(documents);
    if (url.startsWith('/api/v1/documents/') && init?.method === 'DELETE') {
      const id = decodeURIComponent(url.slice('/api/v1/documents/'.length));
      documents = documents.filter((document) => document.document_id !== id);
      return new Response(null, { status: 204 });
    }
    if (url === '/api/v1/query') {
      queries.push(JSON.parse(String(init?.body)));
      if (options.pending) return new Promise<Response>((resolve) => { pendingQueries.push(resolve); });
      return response({ answer: `回答 ${queries.length}`, sources: [], debug: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  });
  return {
    queries, pendingQueries,
    replaceDocuments(next: DocumentRecord[]) { documents = [...next]; },
  };
}

async function showWorkspace(options?: Parameters<typeof workspace>[0]) {
  const state = workspace(options);
  render(<App />);
  await screen.findByRole('checkbox', { name: `提问时使用 ${initialDocuments[0].filename}` });
  return state;
}

async function ask(question: string) {
  await userEvent.type(screen.getByRole('textbox', { name: '输入问题' }), question);
  await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
}

describe('Document query scope', () => {
  it('uses all documents by default and omits the optional scope from the query body', async () => {
    const state = await showWorkspace();
    for (const checkbox of screen.getAllByRole('checkbox')) expect(checkbox).not.toBeChecked();
    expect(screen.queryByRole('button', { name: '使用全部资料' })).not.toBeInTheDocument();

    await ask('默认检索哪些资料？');
    expect(await screen.findByText('回答 1')).toBeInTheDocument();
    expect(state.queries).toHaveLength(1);
    expect(state.queries[0]).not.toHaveProperty('document_ids');
    expect(within(screen.getByText('回答 1').closest('article')!).getByText('提问范围：全部资料')).toBeInTheDocument();
  });

  it('submits selected document IDs and preserves the scope snapshot when selection changes', async () => {
    const state = await showWorkspace();
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' }));
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' }));
    expect(screen.getAllByText('已选 2 份资料').length).toBeGreaterThan(0);

    await ask('比较这两份资料');
    expect(await screen.findByText('回答 1')).toBeInTheDocument();
    expect(state.queries[0].document_ids).toEqual(['doc-a', 'doc-b']);
    expect(screen.getByText('提问范围：检索笔记.md、模型配置.md')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: '使用全部资料' }));
    for (const checkbox of screen.getAllByRole('checkbox')) expect(checkbox).not.toBeChecked();
    expect(screen.getByText('提问范围：检索笔记.md、模型配置.md')).toBeInTheDocument();
    await ask('现在检索全部资料');
    expect(await screen.findByText('回答 2')).toBeInTheDocument();
    expect(state.queries[1]).not.toHaveProperty('document_ids');
    expect(within(screen.getByText('回答 2').closest('article')!).getByText('提问范围：全部资料')).toBeInTheDocument();
    expect(screen.getByText('提问范围：检索笔记.md、模型配置.md')).toBeInTheDocument();
  });

  it('distinguishes files that share the same name by their document IDs', async () => {
    const documents = initialDocuments.map((document) => ({ ...document, filename: '笔记.md' }));
    const state = workspace({ documents });
    render(<App />);
    const controls = await screen.findAllByRole('checkbox', { name: '提问时使用 笔记.md' });
    await userEvent.click(controls[1]);
    expect(controls[0]).not.toBeChecked();
    expect(controls[1]).toBeChecked();
    await ask('只问第二份同名资料');
    expect(await screen.findByText('回答 1')).toBeInTheDocument();
    expect(state.queries[0].document_ids).toEqual(['doc-b']);
    expect(screen.getByText('提问范围：笔记.md')).toBeInTheDocument();
  });

  it('disables scope changes during a query and prevents duplicate Enter submissions', async () => {
    const state = await showWorkspace({ pending: true });
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' }));
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '只依据检索笔记回答');
    act(() => {
      fireEvent.keyDown(composer, { key: 'Enter' });
      fireEvent.keyDown(composer, { key: 'Enter' });
    });
    expect(state.queries).toHaveLength(1);
    expect(state.queries[0].document_ids).toEqual(['doc-a']);
    for (const checkbox of screen.getAllByRole('checkbox')) expect(checkbox).toBeDisabled();
    expect(screen.getByRole('button', { name: '使用全部资料' })).toBeDisabled();
    await act(async () => {
      state.pendingQueries[0](response({ answer: '已限定在检索笔记。', sources: [], debug: null }));
    });
    expect(await screen.findByText('已限定在检索笔记。')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' })).toBeEnabled();
    expect(screen.getByText('提问范围：检索笔记.md')).toBeInTheDocument();
  });

  it('keeps the selected scope after starting a new conversation', async () => {
    const state = await showWorkspace();
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' }));
    await ask('第一轮问题');
    await screen.findByText('回答 1');
    await userEvent.click(screen.getByRole('button', { name: '新建对话' }));
    expect(screen.queryByText('回答 1')).not.toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('');
    expect(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' })).toBeChecked();
    await ask('新对话仍然限定范围');
    await screen.findByText('回答 2');
    expect(state.queries[1].document_ids).toEqual(['doc-b']);
    expect(screen.getByText('提问范围：模型配置.md')).toBeInTheDocument();
  });

  it('blocks queries after deleting a selected document until all-documents scope is explicitly chosen', async () => {
    const state = await showWorkspace();
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' }));
    await userEvent.click(screen.getByRole('button', { name: '删除 检索笔记.md' }));
    expect(await screen.findByText('所选资料已不存在，请重新选择提问范围。')).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole('checkbox', { name: '提问时使用 检索笔记.md' })).not.toBeInTheDocument());
    await userEvent.type(screen.getByRole('textbox', { name: '输入问题' }), '保留的问题');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    fireEvent.keyDown(screen.getByRole('textbox', { name: '输入问题' }), { key: 'Enter' });
    expect(state.queries).toHaveLength(0);

    await userEvent.click(screen.getByRole('button', { name: '使用全部资料' }));
    expect(screen.queryByText('所选资料已不存在，请重新选择提问范围。')).not.toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('保留的问题');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(await screen.findByText('回答 1')).toBeInTheDocument();
    expect(state.queries[0]).not.toHaveProperty('document_ids');
  });

  it('does not silently remove a missing ID from a multi-document selection during refresh', async () => {
    const state = await showWorkspace();
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' }));
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' }));
    state.replaceDocuments([initialDocuments[1]]);
    await userEvent.click(screen.getByRole('button', { name: '刷新工作区' }));
    expect(await screen.findByText('所选资料已不存在，请重新选择提问范围。')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' })).toBeChecked();
    await userEvent.type(screen.getByRole('textbox', { name: '输入问题' }), '不可静默缩小到剩余资料');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    expect(state.queries).toHaveLength(0);
  });

  it('retains the selected scope and question after a failed query and uses it on retry', async () => {
    const state = await showWorkspace({ pending: true });
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' }));
    await ask('失败后保留范围');
    await act(async () => {
      state.pendingQueries[0](response({ code: 'PROVIDER_UNAVAILABLE', detail: 'Upstream failed' }, 502));
    });
    expect(await screen.findByRole('alert')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' })).toBeChecked();
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('');
    expect(within(screen.getByRole('article')).getByText('失败后保留范围')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '重新生成' }));
    expect(state.queries).toHaveLength(2);
    expect(state.queries[1].document_ids).toEqual(['doc-a']);
    await act(async () => {
      state.pendingQueries[1](response({ answer: '重试成功。', sources: [], debug: null }));
    });
    expect(await screen.findByText('重试成功。')).toBeInTheDocument();
    expect(screen.getByText('提问范围：检索笔记.md')).toBeInTheDocument();
  });

  it('retries the original question scope after the current document selection changes', async () => {
    const state = await showWorkspace({ pending: true });
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' }));
    await ask('重试时仍使用原资料');
    await act(async () => {
      state.pendingQueries[0](response({ code: 'PROVIDER_UNAVAILABLE', detail: 'Upstream failed' }, 502));
    });
    await screen.findByRole('alert');
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' }));
    await userEvent.click(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' }));
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    fireEvent.change(composer, { target: { value: '当前范围下的新草稿' } });

    await userEvent.click(screen.getByRole('button', { name: '重新生成' }));
    expect(state.queries).toHaveLength(2);
    expect(state.queries[1]).toMatchObject({ question: '重试时仍使用原资料', document_ids: ['doc-a'] });
    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(composer).toHaveValue('当前范围下的新草稿');
    await act(async () => {
      state.pendingQueries[1](response({ answer: '原范围内重试完成。', sources: [], debug: null }));
    });
    expect(await screen.findByText('原范围内重试完成。')).toBeInTheDocument();
    expect(screen.getByText('提问范围：检索笔记.md')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: '提问时使用 模型配置.md' })).toBeChecked();
    expect(screen.getByRole('checkbox', { name: '提问时使用 检索笔记.md' })).not.toBeChecked();
    expect(composer).toHaveValue('当前范围下的新草稿');
  });
});
