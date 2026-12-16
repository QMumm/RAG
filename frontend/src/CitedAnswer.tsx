import { useCallback, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowUp, ChevronDown, ChevronRight } from 'lucide-react';
import type { Citation } from './api';
import { AnswerMarkdown } from './AnswerMarkdown';
import { FileMark } from './FileMark';

function pageLabel(source: Citation) {
  return source.page_number ? `第 ${source.page_number}${source.page_end && source.page_end > source.page_number ? `–${source.page_end}` : ''} 页` : '';
}

/** Keep numbering, disclosure and round-trip focus local to one answer. */
export function CitedAnswer({ text, sources, onNavigate }: { text: string; sources: Citation[]; onNavigate: () => void }) {
  const id = useId();
  const [expanded, setExpanded] = useState<number[]>([]);
  const [selection, setSelection] = useState<{ index: number; trigger: HTMLButtonElement } | null>(null);
  const sourceButtons = useRef(new Map<number, HTMLButtonElement>());
  const targetId = useCallback((index: number) => `${id}-source-${index}`, [id]);
  const citations = useMemo(() => ({
    count: sources.length,
    label: (index: number) => [sources[index].filename, pageLabel(sources[index])].filter(Boolean).join(' · '),
    targetId,
    select: (index: number, trigger: HTMLButtonElement) => {
      onNavigate();
      setExpanded((current) => current.includes(index) ? current : [...current, index]);
      setSelection({ index, trigger });
    },
  }), [sources, targetId, onNavigate]);

  useLayoutEffect(() => {
    if (!selection) return;
    const target = sourceButtons.current.get(selection.index);
    target?.focus({ preventScroll: true });
    target?.scrollIntoView?.({ block: 'start', inline: 'nearest' });
  }, [selection]);

  const returnToCitation = () => {
    if (!selection?.trigger.isConnected) return;
    onNavigate();
    selection.trigger.focus({ preventScroll: true });
    selection.trigger.scrollIntoView?.({ block: 'center', inline: 'nearest' });
  };

  const allExpanded = sources.length > 0 && expanded.length === sources.length;
  const toggleAllSources = () => {
    setExpanded(allExpanded ? [] : sources.map((_, idx) => idx));
  };

  return <>
    <AnswerMarkdown text={text} citations={citations} />
    {sources.length > 0 && <div className="citations-block">
      <div className="citations-heading">
        <span className="citations-heading-title">参考来源</span>
        <div className="citations-heading-meta">
          <span>{sources.length} 个片段</span>
          {sources.length > 1 && (
            <button type="button" className="citations-toggle-all" onClick={toggleAllSources}>
              {allExpanded ? '收起全部' : '展开全部'}
            </button>
          )}
        </div>
      </div>
      {sources.map((source, index) => {
        const isOpen = expanded.includes(index);
        const page = pageLabel(source);
        return <div id={targetId(index)} className={`citation-card${isOpen ? ' is-open' : ''}${selection?.index === index ? ' is-selected' : ''}`} key={index}>
          <button type="button" ref={(button) => { if (button) sourceButtons.current.set(index, button); else sourceButtons.current.delete(index); }} onClick={() => setExpanded((current) => current.includes(index) ? current.filter((item) => item !== index) : [...current, index])} aria-expanded={isOpen} aria-controls={`${targetId(index)}-text`}>
            <span className="citation-number">{String(index + 1).padStart(2, '0')}</span><FileMark filename={source.filename} /><span className="citation-file"><strong>{source.filename}</strong><small>{page ? `${page} · ` : ''}文本片段</small></span><span className="citation-score">{source.score == null ? 'SOURCE' : source.score.toFixed(3)}</span>{isOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
          </button>
          <div id={`${targetId(index)}-text`} hidden={!isOpen}>
            {isOpen && <><p className="citation-text">{source.text}</p>
              {selection?.index === index && <div className="citation-navigation"><button type="button" onClick={returnToCitation}><ArrowUp size={13} />返回引用</button></div>}
            </>}
          </div>
        </div>;
      })}
    </div>}
  </>;
}
