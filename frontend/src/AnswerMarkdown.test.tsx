import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { AnswerMarkdown } from './AnswerMarkdown';

const clipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  if (clipboardDescriptor) Object.defineProperty(navigator, 'clipboard', clipboardDescriptor);
  else Reflect.deleteProperty(navigator, 'clipboard');
});

describe('Answer Markdown', () => {
  it('renders headings, emphasis, lists, quotations and GFM tables as structured content', () => {
    render(<AnswerMarkdown text={[
      '## 检索策略', '', '使用 **混合检索** 与 `top_k`。', '',
      '- 关键词召回', '- 向量召回', '', '> 根据资料选择策略。', '',
      '| 方法 | 用途 |', '| --- | --- |', '| BM25 | 关键词匹配 |',
    ].join('\n')} />);

    expect(screen.getByRole('heading', { level: 2, name: '检索策略' })).toBeInTheDocument();
    expect(screen.getByText('混合检索').tagName).toBe('STRONG');
    expect(screen.getByText('top_k').tagName).toBe('CODE');
    expect(within(screen.getByRole('list')).getAllByRole('listitem')).toHaveLength(2);
    expect(screen.getByText('根据资料选择策略。').closest('blockquote')).not.toBeNull();
    const table = screen.getByRole('table');
    expect(within(table).getByRole('columnheader', { name: '方法' })).toBeInTheDocument();
    expect(within(table).getByRole('cell', { name: '关键词匹配' })).toBeInTheDocument();
    expect(table.parentElement).toHaveAttribute('tabindex', '0');
  });

  it('preserves fenced code literally, including whitespace and HTML-like characters', () => {
    const code = 'def compare(a, b):\n    return a < b and "<script>"\n';
    const { container } = render(<AnswerMarkdown text={`\`\`\`python\n${code}\`\`\``} />);
    const renderedCode = container.querySelector('pre > code');
    expect(renderedCode?.textContent).toBe(code);
    expect(renderedCode).toHaveClass('language-python');
    expect(container.querySelector('script')).toBeNull();
  });

  it('copies the exact code from each block without fences or other answer text', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    const python = 'def compare(a, b):\n    return a < b and "<script>"\n';
    const shell = 'printf "a  b\\n"\n';
    render(<AnswerMarkdown text={['说明文字。', '', '```python', python + '```', '', '```', shell + '```'].join('\n')} />);
    const buttons = screen.getAllByRole('button', { name: '复制代码' });
    expect(buttons).toHaveLength(2);
    expect(screen.getByText('python')).toBeInTheDocument();
    expect(screen.getByText('代码', { exact: true })).toBeInTheDocument();
    fireEvent.click(buttons[0]);
    await waitFor(() => expect(writeText).toHaveBeenNthCalledWith(1, python));
    fireEvent.click(buttons[1]);
    await waitFor(() => expect(writeText).toHaveBeenNthCalledWith(2, shell));
    expect(writeText).toHaveBeenCalledTimes(2);
  });

  it('offers the exact code for manual copying when the clipboard rejects access', async () => {
    const writeText = vi.fn().mockRejectedValue(new Error('clipboard unavailable'));
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    const code = 'const value = "<script>";\n';
    const { container } = render(<AnswerMarkdown text={`\`\`\`javascript\n${code}\`\`\``} />);
    fireEvent.click(screen.getByRole('button', { name: '复制代码' }));
    expect(await screen.findByRole('textbox', { name: '复制代码的手动复制内容' })).toHaveValue(code);
    expect(container.querySelector('pre')).toHaveAttribute('tabindex', '0');
    expect(container.querySelector('script')).toBeNull();
  });

  it('keeps plain text, source markers and paragraph line breaks readable', () => {
    const text = '第一行 [1]\n第二行，来自资料。';
    const { container } = render(<AnswerMarkdown text={text} />);
    expect(container.querySelector('p')?.textContent).toBe(text);
    expect(container.querySelector('.answer-markdown')).toHaveTextContent('第一行 [1]');
  });

  it('opens links separately with opener protection and renders images without loading them', () => {
    const { container } = render(<AnswerMarkdown text={[
      '[资料](https://example.com/reference)', '',
      '![图示](https://example.com/tracker.png)',
    ].join('\n')} />);
    const link = screen.getByRole('link', { name: '资料' });
    expect(link).toHaveAttribute('href', 'https://example.com/reference');
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    expect(screen.getByRole('link', { name: /图示/ })).toHaveAttribute('href', 'https://example.com/tracker.png');
    expect(container.querySelector('img')).toBeNull();
  });

  it('never activates raw HTML or unsafe link and image URLs', () => {
    const { container } = render(<AnswerMarkdown text={[
      '<script>alert("x")</script>', '',
      '<img src="https://example.com/tracker.png" onerror="alert(1)">', '',
      '[危险脚本](javascript:alert%281%29)', '',
      '[数据链接](data:text/html;base64,PHNjcmlwdD4=)', '',
      '![危险图片](javascript:alert%281%29)',
    ].join('\n')} />);
    expect(container.querySelector('script, img, iframe')).toBeNull();
    for (const anchor of container.querySelectorAll('a')) {
      expect(anchor.getAttribute('href') ?? '').not.toMatch(/^(javascript|data):/i);
    }
    expect(screen.getByText('危险脚本')).toBeInTheDocument();
    expect(screen.getByText('数据链接')).toBeInTheDocument();
  });
});
