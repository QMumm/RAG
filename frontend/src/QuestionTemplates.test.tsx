import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, type Citation } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

async function workspace(sources: Citation[] = []) {
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 1, chunks: 3, indexed_vectors: 3, embedding_model: 'local:test' });
  vi.spyOn(api, 'documents').mockResolvedValue([{
    document_id: 'book', filename: 'book.pdf', size_bytes: 100, chunk_count: 3, created_at: '2026-12-07T00:00:00Z',
  }]);
  const query = vi.spyOn(api, 'query').mockResolvedValue({ answer: '资料支持这一解释。', sources, debug: null });
  render(<App />);
  await screen.findByRole('button', { name: '删除 book.pdf' });
  const composer = screen.getByRole('textbox', { name: '输入问题' }) as HTMLTextAreaElement;
  return { query, composer };
}

describe('Focused question templates', () => {
  it.each([
    ['解释概念', '请解释【填写概念】，并结合资料说明其适用条件与原文依据。', '【填写概念】'],
    ['比较概念', '请比较【填写概念一】和【填写概念二】，说明区别并引用原文依据。', '【填写概念一】'],
    ['核对结论', '请核对“【填写结论】”是否得到资料支持，并说明适用条件和依据。', '【填写结论】'],
  ])('prepares %s for editing without submitting a generic query', async (label, template, placeholder) => {
    const { query, composer } = await workspace();
    await userEvent.click(screen.getByRole('button', { name: new RegExp(label) }));
    expect(composer).toHaveValue(template);
    expect(composer).toHaveFocus();
    expect(composer.value.slice(composer.selectionStart, composer.selectionEnd)).toBe(placeholder);
    expect(query).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    expect(screen.getByText('请先填写问题中的占位内容。')).toBeInTheDocument();
  });

  it('preserves an existing draft when inserting a template', async () => {
    const { query, composer } = await workspace();
    fireEvent.change(composer, { target: { value: '我的问题草稿' } });
    await userEvent.click(screen.getByRole('button', { name: /解释概念/ }));
    expect(composer).toHaveValue('我的问题草稿\n\n请解释【填写概念】，并结合资料说明其适用条件与原文依据。');
    expect(query).not.toHaveBeenCalled();
  });

  it('blocks unresolved placeholders through every submit path and sends after editing', async () => {
    const { query, composer } = await workspace();
    await userEvent.click(screen.getByRole('button', { name: /比较概念/ }));
    fireEvent.keyDown(composer, { key: 'Enter' });
    fireEvent.submit(composer.closest('form')!);
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    expect(query).not.toHaveBeenCalled();
    fireEvent.change(composer, { target: { value: composer.value.replace('【填写概念一】', '监督学习') } });
    fireEvent.keyDown(composer, { key: 'Enter' });
    expect(query).not.toHaveBeenCalled();
    fireEvent.change(composer, { target: { value: composer.value.replace('【填写概念二】', '无监督学习') } });
    expect(screen.queryByText('请先填写问题中的占位内容。')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '发送问题' })).toBeEnabled();
    fireEvent.keyDown(composer, { key: 'Enter' });
    await screen.findByText('资料支持这一解释。');
    expect(query).toHaveBeenCalledTimes(1);
    expect(query).toHaveBeenCalledWith('请比较监督学习和无监督学习，说明区别并引用原文依据。', undefined, expect.any(AbortSignal));
  });

  it.each([
    [362, 364, '第 362–364 页 · 文本片段'],
    [212, 212, '第 212 页 · 文本片段'],
    [121, undefined, '第 121 页 · 文本片段'],
  ])('shows accurate citation pages for %s through %s', async (page, end, label) => {
    const { composer } = await workspace([{
      chunk_id: 'anchor', document_id: 'book', filename: 'book.pdf', page_number: page,
      page_end: end, text: '完整上下文', score: 0.03,
    }]);
    fireEvent.change(composer, { target: { value: '解释这个概念' } });
    fireEvent.keyDown(composer, { key: 'Enter' });
    expect(await screen.findByText(label)).toBeInTheDocument();
  });
});
