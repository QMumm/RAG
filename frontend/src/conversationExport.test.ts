import { afterEach, describe, expect, it, vi } from 'vitest';
import { createElement } from 'react';
import { cleanup, render, screen } from '@testing-library/react';
import ReactMarkdown from 'react-markdown';
import { buildConversationMarkdown, downloadConversation, type ExportChatEntry } from './conversationExport';

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); vi.useRealTimers(); });

const exportedAt = new Date(2026, 11, 7, 8, 30, 45);
const entry = (overrides: Partial<ExportChatEntry> = {}): ExportChatEntry => ({
  id: 'private-entry-id', question: '解释检索流程', result: { answer: '先召回，再生成。', sources: [] },
  createdAt: '2026-12-07T00:00:00Z', scope: '全部资料', status: 'complete', documentIds: ['private-document-id'],
  ...overrides,
});

describe('Conversation Markdown export', () => {
  it('exports every round in order while preserving answer Markdown and code literally', () => {
    const answer = '## 混合检索\n\n| 方法 | 用途 |\n| --- | --- |\n| BM25 | 关键词 |\n\n```python\ndef f(a):\n    return a < 2\n```\n';
    const markdown = buildConversationMarkdown([
      entry({ question: '第一个问题', result: { answer, sources: [] } }),
      entry({ id: 'second', question: '后续问题', scope: 'book.md', result: { answer: '后续回答', sources: [] } }),
    ], exportedAt);
    expect(markdown).toContain(`导出时间：${exportedAt.toISOString()}`);
    expect(markdown).toContain('共 2 轮对话。');
    expect(markdown).toContain(`### 回答\n\n${answer}`);
    expect(markdown.indexOf('第一个问题')).toBeLessThan(markdown.indexOf('后续问题'));
    expect(markdown.indexOf('## 第 1 轮')).toBeLessThan(markdown.indexOf('## 第 2 轮'));
    expect(markdown).toContain('提问时间：2026\\-12\\-07T00:00:00Z');
    expect(markdown).toContain('提问范围：book\\.md');
  });

  it('quotes multiline questions and sources and escapes metadata without enabling HTML', () => {
    const markdown = buildConversationMarkdown([entry({
      question: '# 问题标题\n```js\n<script>alert(1)</script>', scope: '[资料](evil)\n# 冒充标题',
      result: {
        answer: '来自资料 [1]。',
        sources: [
          { chunk_id: 'private-chunk', document_id: 'private-source', filename: 'report_[1]*.pdf', page_number: 2, page_end: 4, text: '> 原文\n第二行 &amp; <b>文字</b>', score: 0.8 },
          { chunk_id: 'second-chunk', document_id: 'private-source', filename: 'summary.md', page_number: 7, text: '单页来源', score: null },
        ],
      },
    })], exportedAt);
    expect(markdown).toContain('> \\# 问题标题  \n> \\`\\`\\`js');
    expect(markdown).toContain('\\<script\\>alert\\(1\\)\\</script\\>');
    expect(markdown).not.toContain('<script>');
    expect(markdown).toContain('提问范围：\\[资料\\]\\(evil\\) \\# 冒充标题');
    expect(markdown).toContain('**report\\_\\[1\\]\\*\\.pdf** · 第 2–4 页');
    expect(markdown).toContain('**summary\\.md** · 第 7 页');
    expect(markdown).toContain('   > \\> 原文  \n   > 第二行 &amp;amp; \\<b\\>文字\\</b\\>');
  });

  it.each([
    ['pending', '正在生成，导出时回答尚未完成。'],
    ['failed', '回答生成失败，可返回工作台重试。'],
    ['stopped', '已停止回答。'],
    ['complete', '此轮没有可导出的回答正文。'],
  ] as const)('exports an explicit %s snapshot without changing the live entry', (status, expected) => {
    const pending = entry({ status, result: null });
    const markdown = buildConversationMarkdown([pending], exportedAt);
    expect(markdown).toContain(expected);
    expect(pending.status).toBe(status);
    expect(pending.result).toBeNull();
  });

  it('excludes retrieval internals and IDs instead of serializing the whole response', () => {
    const source = { chunk_id: 'private-chunk', document_id: 'private-source', filename: 'file.txt', page_number: null, text: '可见原文', score: null };
    const markdown = buildConversationMarkdown([entry({ result: {
      answer: '可见回答', sources: [source],
      debug: {
        stages: { bm25: [{ rank: 1, chunk_id: 'secret-stage-id', filename: 'internal-candidate', page_number: null, text: 'internal-debug-evidence', score: 0.1 }], vector: [], rrf: [], rerank: [] },
        rerank_enabled: false,
        timings_ms: { bm25: 1, vector: 2, rrf: 3, rerank: 0, generation: 4, total: 10 },
        candidate_counts: { bm25: 1, vector: 0, rrf: 0, rerank: 0, final: 1 },
      },
    } })], exportedAt);
    expect(markdown).toContain('可见回答');
    expect(markdown).toContain('可见原文');
    for (const hidden of ['private-', 'secret-stage-id', 'internal-candidate', 'internal-debug-evidence', 'timings_ms', 'candidate_counts']) {
      expect(markdown).not.toContain(hidden);
    }
  });

  describe('answer fence boundaries', () => {
    const source = { chunk_id: 'chunk', document_id: 'book', filename: 'file.txt', page_number: 2, text: '用于核对的来源正文', score: null };
    const exportAnswers = (answer: string) => buildConversationMarkdown([
      entry({ result: { answer, sources: [source] } }),
      entry({ id: 'second', question: '第二轮问题', result: { answer: '第二轮回答', sources: [] } }),
    ], exportedAt);

    it.each([
      ['```', '```'],
      ['~~~python', '~~~'],
      ['```python\nprint(1)', '```'],
      ['   ~~~~python\r\nprint(1)\r\n~~~\r\n```\r\n', '~~~~'],
      ['````python\nprint(1)\n```\n~~~~', '````'],
    ])('isolates an unfinished root fence while retaining the original answer: %s', (answer, closer) => {
      const markdown = exportAnswers(answer);
      expect(markdown).toContain(answer);
      render(createElement(ReactMarkdown, { children: markdown }));
      expect(screen.getByRole('heading', { name: '参考来源', level: 3 })).toBeInTheDocument();
      expect(screen.getByRole('heading', { name: '第 2 轮', level: 2 })).toBeInTheDocument();
      expect(screen.getByText('用于核对的来源正文')).toBeInTheDocument();
      expect(markdown).toContain(`${answer}${/[\r\n]$/.test(answer) ? '' : '\n'}${closer}\n`);
    });

    it.each([
      '```python\nprint(1)\n  ```` \t',
      ' ~~~text\nprint(1)\n   ~~~',
      '```py`thon\n这不是合法的反引号代码围栏。',
      '    ```python\n    这是缩进代码，不能开启根级围栏。',
      '- 列表项\n  ```python\n  print(1)',
      '> ```python\n> print(1)',
      '<div>\n```python',
    ])('leaves closed fences and invalid root openers unchanged: %s', (answer) => {
      const markdown = exportAnswers(answer);
      expect(markdown).toContain(`### 回答\n\n${answer}\n\n### 参考来源`);
      render(createElement(ReactMarkdown, { children: markdown }));
      expect(screen.getByRole('heading', { name: '参考来源', level: 3 })).toBeInTheDocument();
      expect(screen.getByRole('heading', { name: '第 2 轮', level: 2 })).toBeInTheDocument();
    });
  });
});

describe('Conversation download', () => {
  function downloadSpies(throwOnClick = false) {
    vi.useFakeTimers();
    const createObjectURL = vi.fn((_blob: Blob) => 'blob:conversation-export');
    const revokeObjectURL = vi.fn();
    vi.stubGlobal('URL', { createObjectURL, revokeObjectURL });
    const clicked: HTMLAnchorElement[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      expect(this.isConnected).toBe(true);
      clicked.push(this);
      if (throwOnClick) throw new Error('download unavailable');
    });
    return { createObjectURL, revokeObjectURL, clicked };
  }

  it('downloads a Markdown file and cleans up its anchor and object URL after initiation', () => {
    const { createObjectURL, revokeObjectURL, clicked } = downloadSpies();
    downloadConversation([entry()], exportedAt);
    expect(clicked).toHaveLength(1);
    expect(clicked[0].download).toBe('rag-conversation-20261207-083045.md');
    expect(clicked[0].href).toBe('blob:conversation-export');
    expect(clicked[0].hidden).toBe(true);
    expect(clicked[0].isConnected).toBe(false);
    const blob = createObjectURL.mock.calls[0][0] as Blob;
    expect(blob).toBeInstanceOf(Blob);
    expect(blob.type).toBe('text/markdown;charset=utf-8');
    expect(blob.size).toBe(new Blob([buildConversationMarkdown([entry()], exportedAt)]).size);
    expect(revokeObjectURL).not.toHaveBeenCalled();
    vi.runAllTimers();
    expect(revokeObjectURL).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:conversation-export');
  });

  it('does nothing for an empty conversation', () => {
    const { createObjectURL, clicked } = downloadSpies();
    downloadConversation([], exportedAt);
    expect(createObjectURL).not.toHaveBeenCalled();
    expect(clicked).toHaveLength(0);
  });

  it('still releases its temporary resources if the browser cannot initiate a download', () => {
    const { revokeObjectURL, clicked } = downloadSpies(true);
    expect(() => downloadConversation([entry()], exportedAt)).toThrow('download unavailable');
    expect(clicked[0].isConnected).toBe(false);
    vi.runAllTimers();
    expect(revokeObjectURL).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:conversation-export');
  });
});
