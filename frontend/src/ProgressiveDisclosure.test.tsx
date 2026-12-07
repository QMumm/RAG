import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function workspace() {
  let documents: { document_id: string; filename: string; size_bytes: number; chunk_count: number; created_at: string }[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = String(input);
    const json = (value: unknown) => new Response(JSON.stringify(value), { headers: { 'Content-Type': 'application/json' } });
    if (url === '/health') return json({ status: 'ok', documents: documents.length, chunks: documents.length, indexed_vectors: documents.length, embedding_model: 'ollama:test' });
    if (url === '/api/v1/documents' && init?.method === 'POST') {
      documents = [{ document_id: 'new', filename: '上传后的资料.md', size_bytes: 100, chunk_count: 1, created_at: new Date().toISOString() }];
      return json(documents[0]);
    }
    if (url === '/api/v1/documents') return json(documents);
    if (url === '/api/v1/query') return json({ answer: '资料中的回答。', sources: [], debug: null });
    throw new Error(`Unexpected request: ${url}`);
  });
  render(<App />);
}

describe('Progressive disclosure', () => {
  it('opens learning tools only on request and preserves question drafts', async () => {
    workspace();
    await screen.findByText('服务已连接');
    expect(screen.queryByRole('combobox', { name: '切分策略' })).not.toBeInTheDocument();
    const composer = screen.getByRole('textbox', { name: '输入问题' });
    await userEvent.type(composer, '保留我的问题');
    const toggle = screen.getByRole('button', { name: '切分实验' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    await userEvent.click(toggle);
    expect(screen.getByRole('combobox', { name: '切分策略' })).toBeInTheDocument();
    await userEvent.click(toggle);
    expect(screen.queryByRole('combobox', { name: '切分策略' })).not.toBeInTheDocument();
    expect(composer).toHaveValue('保留我的问题');
  });

  it('keeps retrieval details closed until requested and supports closing them', async () => {
    workspace();
    await screen.findByText('服务已连接');
    expect(screen.queryByRole('heading', { name: '检索链路' })).not.toBeInTheDocument();
    const toggle = screen.getByRole('button', { name: '检索链路' });
    await userEvent.click(toggle);
    const inspector = screen.getByRole('tabpanel', { name: 'RAG 检索流程检查' });
    expect(within(inspector).getByRole('heading', { name: '检索链路' })).toBeInTheDocument();
    await userEvent.click(within(inspector).getByRole('button', { name: '关闭检索链路' }));
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(toggle).toHaveFocus();
    expect(screen.queryByRole('heading', { name: '检索链路' })).not.toBeInTheDocument();
  });

  it('leaves the answer workspace active after uploading instead of switching to the library', async () => {
    workspace();
    await screen.findByText('服务已连接');
    await userEvent.click(screen.getByRole('tab', { name: '资料' }));
    await userEvent.type(screen.getByRole('textbox', { name: '输入问题' }), '上传完成继续问');
    await userEvent.upload(screen.getByLabelText('上传学习资料'), new File(['lesson'], '资料.md', { type: 'text/markdown' }));
    await screen.findByText('上传后的资料.md');
    expect(screen.getByRole('tab', { name: '问答' })).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('textbox', { name: '输入问题' })).toHaveValue('上传完成继续问');
  });

  it('returns to the answer after asking and can reopen inspection for the latest answer', async () => {
    workspace();
    await screen.findByText('服务已连接');
    const toggle = screen.getByRole('button', { name: '检索链路' });
    await userEvent.click(toggle);
    await userEvent.type(screen.getByRole('textbox', { name: '输入问题' }), '资料是什么？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    await screen.findByText('资料中的回答。');
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByRole('tab', { name: '问答' })).toHaveAttribute('aria-selected', 'true');
    await userEvent.click(toggle);
    expect(screen.getByText('当前回答没有检索调试数据')).toBeInTheDocument();
  });
});
