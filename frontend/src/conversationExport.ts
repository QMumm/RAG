import type { QueryResult } from './api';
import { fromMarkdown } from 'mdast-util-from-markdown';

export type ExportChatEntry = {
  id: string;
  question: string;
  result: QueryResult | null;
  createdAt: string;
  scope: string;
  status: 'pending' | 'complete' | 'failed' | 'stopped';
  documentIds?: string[];
};

const missingAnswers: Record<ExportChatEntry['status'], string> = {
  pending: '正在生成，导出时回答尚未完成。',
  failed: '回答生成失败，可返回工作台重试。',
  stopped: '已停止回答。',
  complete: '此轮没有可导出的回答正文。',
};

function escapeMarkdown(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/[\\`*_{}\[\]()<>#+\-.!|~]/g, '\\$&');
}

function metadata(value: string): string {
  return escapeMarkdown(value.replace(/\r\n?|\n/g, ' '));
}

function quote(value: string, indent = ''): string {
  return value.split(/\r\n?|\n/).map((line) => `${indent}> ${escapeMarkdown(line)}  `).join('\n');
}

function closeAnswerFence(answer: string): string {
  const last = fromMarkdown(answer).children.at(-1);
  if (last?.type !== 'code' || last.position?.start.offset == null || last.position.end.offset == null) return answer;
  const lines = answer.slice(last.position.start.offset, last.position.end.offset).split(/\r\n?|\n/);
  const opening = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(lines[0]);
  if (!opening || (opening[1][0] === '`' && opening[2].includes('`'))) return answer;
  const closing = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(lines.at(-1) ?? '');
  if (lines.length > 1 && closing && closing[1][0] === opening[1][0] && closing[1].length >= opening[1].length) return answer;
  // A root fence may end implicitly at EOF on screen; close it before appending other rounds.
  return `${answer}${/[\r\n]$/.test(answer) ? '' : '\n'}${opening[1]}\n`;
}

/** Export only the visible conversation and its sources, without retrieval or model internals. */
export function buildConversationMarkdown(entries: readonly ExportChatEntry[], exportedAt = new Date()): string {
  const sections = ['# RAG 对话', `导出时间：${exportedAt.toISOString()}\n\n共 ${entries.length} 轮对话。`];
  entries.forEach((entry, index) => {
    const result = entry.status === 'complete' ? entry.result : null;
    const parts = [
      `## 第 ${index + 1} 轮`,
      `提问时间：${metadata(entry.createdAt)}  \n提问范围：${metadata(entry.scope)}`,
      '### 问题',
      quote(entry.question),
      '### 回答',
      result?.answer ? closeAnswerFence(result.answer) : missingAnswers[entry.status],
    ];
    if (result?.sources.length) {
      parts.push('### 参考来源');
      result.sources.forEach((source, sourceIndex) => {
        const page = source.page_number != null && source.page_number > 0
          ? ` · 第 ${source.page_number}${source.page_end != null && source.page_end > source.page_number ? `–${source.page_end}` : ''} 页`
          : '';
        parts.push(`${sourceIndex + 1}. **${metadata(source.filename)}**${page}\n\n${quote(source.text, '   ')}`);
      });
    }
    sections.push(parts.join('\n\n'));
  });
  return `${sections.join('\n\n')}\n`;
}

function exportFilename(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, '0');
  const day = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}`;
  const time = `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
  return `rag-conversation-${day}-${time}.md`;
}

export function downloadConversation(entries: readonly ExportChatEntry[], exportedAt = new Date()): void {
  if (!entries.length) return;
  const markdown = buildConversationMarkdown(entries, exportedAt);
  const anchor = document.createElement('a');
  const url = URL.createObjectURL(new Blob([markdown], { type: 'text/markdown;charset=utf-8' }));
  try {
    anchor.href = url;
    anchor.download = exportFilename(exportedAt);
    anchor.hidden = true;
    document.body.append(anchor);
    anchor.click();
  } finally {
    anchor.remove();
    // Give the browser time to begin reading the download before releasing its URL.
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}
