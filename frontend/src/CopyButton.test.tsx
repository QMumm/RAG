import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { CopyButton } from './CopyButton';

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); vi.useRealTimers(); });

function clipboard(writeText = vi.fn().mockResolvedValue(undefined)) {
  vi.stubGlobal('navigator', { clipboard: { writeText } });
  return writeText;
}

describe('Copy feedback', () => {
  it('copies exact text and announces success only after the clipboard resolves', async () => {
    let resolve!: () => void;
    const write = clipboard(vi.fn(() => new Promise<void>((yes) => { resolve = yes; })));
    const text = '## 回答\n\n```python\n    print("<tag>")\n```\n';
    render(<CopyButton text={text} label="复制回答" />);
    const button = screen.getByRole('button', { name: '复制回答' });
    fireEvent.click(button);
    fireEvent.click(button);
    expect(write).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledWith(text);
    expect(screen.queryByText('已复制')).not.toBeInTheDocument();
    expect(button).toBeDisabled();
    await act(async () => { resolve(); });
    expect(button).toBeEnabled();
    expect(screen.getByRole('status')).toHaveTextContent('已复制');
  });

  it.each(['denied', 'unavailable'])('provides manual text without stealing focus when the clipboard is %s', async (mode) => {
    if (mode === 'denied') clipboard(vi.fn().mockRejectedValue(new Error('Permission denied')));
    else vi.stubGlobal('navigator', {});
    render(<><CopyButton text={'保留原始内容\n  缩进'} label="复制回答" /><input aria-label="问题草稿" /></>);
    fireEvent.click(screen.getByRole('button', { name: '复制回答' }));
    const draft = screen.getByRole('textbox', { name: '问题草稿' });
    draft.focus();
    const manual = await screen.findByRole('textbox', { name: '复制回答的手动复制内容' });
    expect(manual).toHaveValue('保留原始内容\n  缩进');
    expect(draft).toHaveFocus();
    expect(screen.getByRole('status')).toHaveTextContent('复制失败');
    fireEvent.focus(manual);
    const textarea = manual as HTMLTextAreaElement;
    expect(textarea.value.slice(textarea.selectionStart, textarea.selectionEnd)).toBe(textarea.value);
  });

  it('ignores a late clipboard response after the copied content changes', async () => {
    let resolve!: () => void;
    clipboard(vi.fn(() => new Promise<void>((yes) => { resolve = yes; })));
    const { rerender } = render(<CopyButton text="旧回答" label="复制回答" />);
    fireEvent.click(screen.getByRole('button', { name: '复制回答' }));
    rerender(<CopyButton text="新回答" label="复制回答" />);
    await act(async () => { resolve(); });
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '复制回答' })).toBeEnabled();
  });

  it('clears the confirmation before the next copy', async () => {
    vi.useFakeTimers();
    const write = clipboard();
    render(<CopyButton text="正文" label="复制回答" />);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: '复制回答' })); });
    expect(screen.getByRole('status')).toHaveTextContent('已复制');
    act(() => { vi.advanceTimersByTime(2000); });
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: '复制回答' })); });
    expect(write).toHaveBeenCalledTimes(2);
    expect(screen.getByRole('status')).toHaveTextContent('已复制');
  });
});
