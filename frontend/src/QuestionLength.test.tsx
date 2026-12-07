import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

async function workspace() {
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'test' });
  vi.spyOn(api, 'documents').mockResolvedValue([]);
  const query = vi.spyOn(api, 'query').mockResolvedValue({ answer: '长度有效，已完成回答。', sources: [] });
  render(<App />);
  await screen.findByText('服务已连接');
  return { query, composer: screen.getByRole('textbox', { name: '输入问题' }) };
}

describe('Question length validation', () => {
  it.each(['click', 'Enter', 'form'] as const)('keeps an overlong draft and blocks %s submission until it is shortened', async (path) => {
    const { query, composer } = await workspace();
    const draft = ` \n${'问'.repeat(4001)}\n `;
    fireEvent.change(composer, { target: { value: draft } });
    const send = screen.getByRole('button', { name: '发送问题' });
    expect(send).toBeDisabled();
    expect(composer).toHaveAttribute('aria-invalid', 'true');
    expect(composer).toHaveAccessibleDescription('问题最多 4000 个字符，当前 4001 个。请缩短后再发送。');
    expect(composer).not.toHaveAttribute('maxlength');
    if (path === 'click') await userEvent.click(send);
    else if (path === 'Enter') fireEvent.keyDown(composer, { key: 'Enter' });
    else fireEvent.submit(composer.closest('form')!);
    expect(query).not.toHaveBeenCalled();
    expect(composer).toHaveValue(draft);
    expect(screen.queryByRole('article')).not.toBeInTheDocument();

    fireEvent.change(composer, { target: { value: '缩短后的问题' } });
    expect(composer).not.toHaveAttribute('aria-invalid');
    expect(composer).not.toHaveAttribute('aria-describedby');
    expect(send).toBeEnabled();
    expect(screen.queryByText(/问题最多 4000 个字符/)).not.toBeInTheDocument();
    await userEvent.click(send);
    await screen.findByText('长度有效，已完成回答。');
    expect(query).toHaveBeenCalledWith('缩短后的问题', undefined, expect.any(AbortSignal));
  });

  it('accepts exactly 4000 characters after trimming surrounding whitespace', async () => {
    const { query, composer } = await workspace();
    const question = '问'.repeat(4000);
    fireEvent.change(composer, { target: { value: `  \n${question}\n\t ` } });
    expect(screen.getByRole('button', { name: '发送问题' })).toBeEnabled();
    expect(screen.queryByText(/问题最多 4000 个字符/)).not.toBeInTheDocument();
    fireEvent.keyDown(composer, { key: 'Enter' });
    await screen.findByText('长度有效，已完成回答。');
    expect(query).toHaveBeenCalledWith(question, undefined, expect.any(AbortSignal));
  });

  it('counts Unicode code points like the backend rather than UTF-16 code units', async () => {
    const { query, composer } = await workspace();
    const question = '😀'.repeat(4000);
    fireEvent.change(composer, { target: { value: `${question}😀` } });
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    expect(composer).toHaveAccessibleDescription('问题最多 4000 个字符，当前 4001 个。请缩短后再发送。');
    fireEvent.change(composer, { target: { value: question } });
    expect(screen.getByRole('button', { name: '发送问题' })).toBeEnabled();
    fireEvent.submit(composer.closest('form')!);
    await screen.findByText('长度有效，已完成回答。');
    expect(query).toHaveBeenCalledWith(question, undefined, expect.any(AbortSignal));
  });

  it('keeps both the template and length descriptions when both need correction', async () => {
    const { query, composer } = await workspace();
    fireEvent.change(composer, { target: { value: `【填写概念】${'问'.repeat(4000)}` } });
    expect(composer).toHaveAttribute('aria-describedby', 'question-template-hint question-length-hint');
    expect(composer).toHaveAccessibleDescription(/请先填写问题中的占位内容。.*问题最多 4000 个字符/);
    fireEvent.change(composer, { target: { value: '【填写概念】' } });
    expect(composer).toHaveAttribute('aria-describedby', 'question-template-hint');
    expect(composer).toHaveAccessibleDescription('请先填写问题中的占位内容。');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    expect(query).not.toHaveBeenCalled();
  });
});
