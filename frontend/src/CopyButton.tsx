import { useEffect, useRef, useState } from 'react';
import { Check, Copy, LoaderCircle } from 'lucide-react';
import './CopyButton.css';

export function CopyButton({ text, label, className = '' }: { text: string; label: string; className?: string }) {
  const [state, setState] = useState<'idle' | 'copying' | 'copied' | 'failed'>('idle');
  const version = useRef(0);
  const inFlight = useRef(false);
  const resetTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    version.current += 1;
    inFlight.current = false;
    setState('idle');
    return () => {
      version.current += 1;
      if (resetTimer.current !== null) clearTimeout(resetTimer.current);
    };
  }, [text]);

  const copy = async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    const request = ++version.current;
    if (resetTimer.current !== null) clearTimeout(resetTimer.current);
    setState('copying');
    try {
      await navigator.clipboard.writeText(text);
      if (request !== version.current) return;
      setState('copied');
      resetTimer.current = setTimeout(() => {
        if (request === version.current) setState('idle');
      }, 2000);
    } catch {
      if (request === version.current) setState('failed');
    } finally {
      if (request === version.current) inFlight.current = false;
    }
  };

  return <span className={`copy-control${state === 'failed' ? ' is-failed' : ''}`}>
    <button type="button" className={`copy-button ${className}`} aria-label={label} title={state === 'copied' ? '已复制' : label} disabled={state === 'copying'} onClick={() => void copy()}>
      {state === 'copied' ? <Check size={15} /> : state === 'copying' ? <LoaderCircle size={15} className="spin" /> : <Copy size={15} />}
    </button>
    {state === 'copied' && <span className="copy-feedback" role="status">已复制</span>}
    {state === 'failed' && <span className="copy-fallback">
      <span className="copy-feedback" role="status">复制失败，可选择下方内容手动复制，或再次点击重试。</span>
      <textarea readOnly aria-label={`${label}的手动复制内容`} value={text} rows={3} onFocus={(event) => event.currentTarget.select()} />
    </span>}
  </span>;
}
