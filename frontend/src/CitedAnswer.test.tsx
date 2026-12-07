import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { CitedAnswer } from './CitedAnswer';
import type { Citation } from './api';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const sources: Citation[] = [
  { chunk_id: 'same-chunk', document_id: 'book', filename: '检索笔记.pdf', page_number: 2, page_end: 4, text: '第一个来源的完整原文。', score: 0.8 },
  { chunk_id: 'other-chunk', document_id: 'book', filename: '模型配置.md', page_number: null, text: '第二个来源的完整原文。', score: null },
];

describe('Answer citations and source navigation', () => {
  it('opens the numbered source, focuses its disclosure, and returns to the exact occurrence by keyboard', async () => {
    const user = userEvent.setup();
    const onNavigate = vi.fn();
    render(<CitedAnswer text={'第一处依据 [1]。第二处依据 [1]。还有其他来源 [2]。'} sources={sources} onNavigate={onNavigate} />);
    const references = screen.getAllByRole('button', { name: '查看来源 1：检索笔记.pdf · 第 2–4 页' });
    const disclosure = screen.getByRole('button', { name: /01.*检索笔记.pdf.*第 2–4 页/ });
    expect(disclosure).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByText(sources[0].text)).not.toBeInTheDocument();

    references[1].focus();
    await user.keyboard('{Enter}');
    expect(disclosure).toHaveFocus();
    expect(disclosure).toHaveAttribute('aria-expanded', 'true');
    expect(document.getElementById(references[1].getAttribute('aria-controls')!)).toContainElement(disclosure);
    expect(screen.getByText(sources[0].text)).toBeVisible();
    await user.click(screen.getByRole('button', { name: '返回引用' }));
    expect(references[1]).toHaveFocus();

    await user.keyboard(' ');
    expect(disclosure).toHaveFocus();
    expect(disclosure).toHaveAttribute('aria-expanded', 'true');
    expect(onNavigate).toHaveBeenCalledTimes(3);
    await user.click(screen.getByRole('button', { name: '查看来源 2：模型配置.md' }));
    expect(screen.getByText(sources[0].text)).toBeVisible();
    expect(screen.getByText(sources[1].text)).toBeVisible();
    expect(screen.getAllByRole('button', { name: '返回引用' })).toHaveLength(1);
  });

  it('enhances prose in headings, emphasis, lists, quotes and table cells without changing answer text', () => {
    const { container } = render(<CitedAnswer text={[
      '## 标题 [1]', '', '**强调 [1]**', '', '- 项目 [2]', '', '> 引文 [1]', '',
      '| 依据 |', '| --- |', '| [2] |',
    ].join('\n')} sources={sources} onNavigate={vi.fn()} />);
    expect(screen.getAllByRole('button', { name: /^查看来源/ })).toHaveLength(5);
    expect(within(screen.getByRole('heading')).getByRole('button')).toHaveTextContent('[1]');
    expect(within(screen.getByRole('cell')).getByRole('button')).toHaveTextContent('[2]');
    expect(container.querySelector('strong .answer-citation')).not.toBeNull();
    expect(container.querySelector('blockquote .answer-citation')).not.toBeNull();
    expect(container.querySelector('.answer-markdown')?.textContent).toContain('强调 [1]');
  });

  it('leaves code, links, images, reference definitions and footnotes as Markdown', () => {
    const { container } = render(<CitedAnswer text={[
      '正常引用 [1]，无效编号 [0] [01] [3] [999999999999999999999]。', '',
      '`代码 [1]`', '', '```txt', '代码块 [1]', '```', '',
      '[链接 [1]](https://example.com)', '', '![图片 [1]](https://example.com/image.png)', '',
      '[参考 [1]][ref]', '', '[ref]: https://example.com/reference', '',
      '脚注[^note]', '', '[^note]: 脚注里的 [1]。',
    ].join('\n')} sources={sources} onNavigate={vi.fn()} />);
    expect(screen.getAllByRole('button', { name: /^查看来源/ })).toHaveLength(1);
    expect(container.querySelector('code')?.textContent).toBe('代码 [1]');
    expect(container.querySelector('pre code')?.textContent).toBe('代码块 [1]\n');
    expect(screen.getByRole('link', { name: '链接 [1]' })).toHaveAttribute('href', 'https://example.com');
    expect(screen.getByRole('link', { name: '参考 [1]' })).toHaveAttribute('href', 'https://example.com/reference');
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('.answer-markdown')).toHaveTextContent('[0] [01] [3] [999999999999999999999]');
  });

  it('keeps identical source and chunk numbers independent between answers and after rerenders', async () => {
    const user = userEvent.setup();
    const onNavigate = vi.fn();
    const view = render(<><section aria-label="第一轮"><CitedAnswer text="第一轮 [1]" sources={sources} onNavigate={onNavigate} /></section><section aria-label="第二轮"><CitedAnswer text="第二轮 [1]" sources={sources} onNavigate={onNavigate} /></section></>);
    const rounds = ['第一轮', '第二轮'].map((name) => screen.getByRole('region', { name }));
    const first = within(rounds[0]).getByRole('button', { name: /^查看来源/ });
    const second = within(rounds[1]).getByRole('button', { name: /^查看来源/ });
    expect(first.getAttribute('aria-controls')).not.toBe(second.getAttribute('aria-controls'));
    await user.click(second);
    expect(within(rounds[0]).queryByText(sources[0].text)).not.toBeInTheDocument();
    expect(within(rounds[1]).getByText(sources[0].text)).toBeVisible();
    view.rerender(<><section aria-label="第一轮"><CitedAnswer text="第一轮 [1]" sources={sources} onNavigate={onNavigate} /></section><section aria-label="第二轮"><CitedAnswer text="第二轮 [1]" sources={sources} onNavigate={onNavigate} /></section></>);
    expect(within(rounds[1]).getByText(sources[0].text)).toBeVisible();
    await user.click(within(rounds[1]).getByRole('button', { name: '返回引用' }));
    expect(second).toHaveFocus();
  });

  it.each([
    {
      name: 'mixed literal and escaped markers in one text node',
      text: String.raw`普通 [1]，转义 \[2]，结尾 [2]。`,
      rendered: '普通 [1]，转义 [2]，结尾 [2]。', references: ['[1]', '[2]'],
    },
    {
      name: 'numeric and named character references',
      text: '&#91;1&#93; &lbrack;2&rbrack; [2]',
      rendered: '[1] [2] [2]', references: ['[2]'],
    },
    {
      name: 'only escaped or encoded brackets',
      text: String.raw`\[1\] &#91;2&#93; [1\] &#91;1] [2&#93;`,
      rendered: '[1] [2] [1] [1] [2]', references: [],
    },
    {
      name: 'an escaped backslash before a literal marker',
      text: String.raw`\\[1]，\\\[2]`,
      rendered: String.raw`\[1]，\[2]`, references: ['[1]'],
    },
    {
      name: 'decoded entity prefixes before literal markers',
      text: '&amp; &NotEqualTilde; &#x1F600; [2]',
      rendered: '& ≂̸ 😀 [2]', references: ['[2]'],
    },
    {
      name: 'CRLF text with escaped and entity markers',
      text: '首行 \\[1] 与 [2]\r\n实体 &#91;1&#93; 与 [1]',
      rendered: '首行 [1] 与 [2]\r\n实体 [1] 与 [1]', references: ['[2]', '[1]'],
    },
    {
      name: 'blockquote continuation prefixes and CRLF',
      text: '> 首行 [1]\r\n> 后行 &amp; \\[2] 与 [2]',
      rendered: '首行 [1]\r\n后行 & [2] 与 [2]', references: ['[1]', '[2]'],
    },
    {
      name: 'list continuation indentation',
      text: '- 首行 [1]\n  后行 \\[1] 与 [2]',
      rendered: '首行 [1]\n后行 [1] 与 [2]', references: ['[1]', '[2]'],
    },
  ])('preserves $name while enhancing only literal citations', ({ text, rendered, references }) => {
    const { container } = render(<CitedAnswer text={text} sources={sources} onNavigate={vi.fn()} />);
    expect(screen.queryAllByRole('button', { name: /^查看来源/ }).map((button) => button.textContent)).toEqual(references);
    expect(container.querySelector('.answer-markdown p, .answer-markdown li')?.textContent).toBe(rendered);
  });

  it('keeps markers as text when the answer has no sources', () => {
    render(<CitedAnswer text="没有资料 [1]。" sources={[]} onNavigate={vi.fn()} />);
    expect(screen.queryByRole('button', { name: /^查看来源/ })).not.toBeInTheDocument();
    expect(screen.getByText('没有资料 [1]。')).toBeInTheDocument();
  });
});
