import { memo, useMemo } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { CopyButton } from './CopyButton';
import { remarkCitations } from './remarkCitations';
import './AnswerMarkdown.css';

const components: Components = {
  a: ({ href, children, title }) => href
    ? <a href={href} title={title} target="_blank" rel="noopener noreferrer">{children}</a>
    : <span>{children}</span>,
  // Model output can include remote images; display their links without fetching them.
  img: ({ src, alt }) => src
    ? <a href={src} target="_blank" rel="noopener noreferrer">图片：{alt || '查看图片'}</a>
    : <span>{alt || '图片'}</span>,
  table: ({ children }) => <div className="answer-table-scroll" role="region" aria-label="回答表格" tabIndex={0}><table>{children}</table></div>,
  pre: ({ children, node }) => {
    const code = node?.children.find((child) => child.type === 'element' && child.tagName === 'code');
    const text = code?.type === 'element'
      ? code.children.map((child) => child.type === 'text' ? child.value : '').join('') : '';
    const classes = code?.type === 'element' ? code.properties.className : undefined;
    const language = Array.isArray(classes)
      ? classes.map(String).find((value) => value.startsWith('language-'))?.slice('language-'.length) : undefined;
    return <div className="answer-code-block"><div className="answer-code-header"><span className="answer-code-language">{language || '代码'}</span><CopyButton text={text} label="复制代码" /></div><pre tabIndex={0} aria-label="代码块">{children}</pre></div>;
  },
};
const remarkPlugins = [remarkGfm];

type CitationControls = {
  count: number;
  label: (index: number) => string;
  targetId: (index: number) => string;
  select: (index: number, trigger: HTMLButtonElement) => void;
};

export const AnswerMarkdown = memo(function AnswerMarkdown({ text, citations }: { text: string; citations?: CitationControls }) {
  const renderedComponents = useMemo<Components>(() => citations ? {
    ...components,
    button: ({ node, children }) => {
      const index = Number(node?.properties['data-citation-index']);
      if (!Number.isInteger(index) || index < 0 || index >= citations.count) return <span>{children}</span>;
      return <button type="button" className="answer-citation" aria-label={`查看来源 ${index + 1}：${citations.label(index)}`} title={citations.label(index)} aria-controls={citations.targetId(index)} onClick={(event) => citations.select(index, event.currentTarget)}>{children}</button>;
    },
  } : components, [citations]);
  const plugins = useMemo(() => citations ? [...remarkPlugins, [remarkCitations, citations.count] as [typeof remarkCitations, number]] : remarkPlugins, [citations?.count]);
  return <div className="answer-text answer-markdown"><ReactMarkdown remarkPlugins={plugins} components={renderedComponents}>{text}</ReactMarkdown></div>;
});
