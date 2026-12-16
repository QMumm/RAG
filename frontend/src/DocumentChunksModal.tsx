import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, FileText, LoaderCircle, RefreshCw, Search, X } from 'lucide-react';
import { api, ApiError, chunksPerPage, type DocumentChunkPage, type DocumentChunksResponse, type DocumentRecord } from './api';
import { CopyButton } from './CopyButton';
import { FileMark } from './FileMark';

function formatSize(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function searchPattern(query: string, global = false): RegExp {
  return new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), global ? 'giu' : 'iu');
}

function highlightMatches(text: string, query: string): ReactNode {
  if (!query) return text;
  const parts: ReactNode[] = [];
  let cursor = 0;
  // Case conversion can change Unicode string length; keep offsets in the original text.
  for (const match of text.matchAll(searchPattern(query, true))) {
    const matchIndex = match.index;
    if (matchIndex > cursor) parts.push(text.slice(cursor, matchIndex));
    parts.push(
      <mark className="chunk-highlight" key={matchIndex}>
        {match[0]}
      </mark>,
    );
    cursor = matchIndex + match[0].length;
  }
  if (cursor < text.length) parts.push(text.slice(cursor));
  return parts.length > 0 ? parts : text;
}

type ChunkModalProps = {
  document: DocumentRecord;
  onClose: () => void;
};

export function DocumentChunksModal(props: ChunkModalProps) {
  return <ChunkPreview key={props.document.document_id} {...props} />;
}

function ChunkPreview({ document: doc, onClose }: ChunkModalProps) {
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const focusPageContent = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const [data, setData] = useState<DocumentChunksResponse | DocumentChunkPage | null>(null);
  const remotePage = data && 'page' in data ? data : null;
  const localData = remotePage ? null : data;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ message: string; requestId?: string } | null>(null);
  const [filter, setFilter] = useState('');
  const [request, setRequest] = useState({ page: 1, query: '', debounce: false });
  const { page, query } = request;
  const [pageDraft, setPageDraft] = useState('1');

  useEffect(() => {
    // Older servers ignore paging parameters and return the complete document once.
    if (localData) return;
    const controller = new AbortController();
    const { signal } = controller;
    const load = async () => {
      try {
        const response = await api.documentChunks(doc.document_id, signal, request.page, request.query);
        if (!signal.aborted) setData(response);
      } catch (failure) {
        if (signal.aborted) return;
        setError({
          message: failure instanceof Error ? failure.message : '无法读取文档切分片段。',
          requestId: failure instanceof ApiError ? failure.requestId : undefined,
        });
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    };
    const timer = request.debounce ? window.setTimeout(load, 250) : undefined;
    if (!request.debounce) void load();
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [doc.document_id, localData, request]);

  const requestPage = (nextPage: number, nextQuery: string, debounce = false) => {
    setLoading(!localData);
    setError(null);
    setRequest({ page: nextPage, query: nextQuery, debounce });
  };

  const changeFilter = (value: string) => {
    setFilter(value);
    const nextQuery = value.trim();
    if (nextQuery === query) return;
    focusPageContent.current = false;
    requestPage(1, nextQuery, Boolean(nextQuery));
  };

  useEffect(() => {
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeRef.current?.focus();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseRef.current();
      }
      if (event.key === 'Tab') {
        const controls = panelRef.current?.querySelectorAll<HTMLElement>(
          'button:not(:disabled), input:not(:disabled), [tabindex="0"]',
        );
        if (!controls?.length) return;
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (event.shiftKey && (document.activeElement === first || !panelRef.current?.contains(document.activeElement))) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && (document.activeElement === last || !panelRef.current?.contains(document.activeElement))) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      document.removeEventListener('keydown', onKeyDown);
      previousFocus?.focus();
    };
  }, []);

  const stats = useMemo(() => {
    if (!data?.chunk_count) return null;
    const avgChars = Math.round(data.total_chars / data.chunk_count);
    if ('page' in data) {
      return { minChars: data.min_chars, maxChars: data.max_chars, avgChars, maxPage: data.max_page };
    }
    let minChars = Infinity;
    let maxChars = 0;
    let maxPage: number | null = null;
    for (const chunk of data.chunks) {
      minChars = Math.min(minChars, chunk.char_count);
      maxChars = Math.max(maxChars, chunk.char_count);
      if (chunk.page_number != null) maxPage = Math.max(maxPage ?? 0, chunk.page_number);
    }
    return { minChars, maxChars, avgChars, maxPage };
  }, [data]);

  const localMatches = useMemo(() => {
    if (!localData) return [];
    if (!query) return localData.chunks;
    const pattern = searchPattern(query);
    return localData.chunks.filter((chunk) =>
      pattern.test(chunk.text)
      || (chunk.page_number != null && pattern.test(`第 ${chunk.page_number} 页`)),
    );
  }, [localData, query]);

  const matchedCount = remotePage?.matched_count ?? localMatches.length;
  const pageSize = remotePage?.page_size ?? chunksPerPage;
  const totalPages = Math.max(1, Math.ceil(matchedCount / pageSize));
  const currentPage = remotePage?.page ?? Math.min(page, totalPages);
  const pageStart = (currentPage - 1) * pageSize;
  const pageChunks = remotePage?.chunks ?? localMatches.slice(pageStart, pageStart + pageSize);
  const jumpPageNumber = Number(pageDraft);
  const jumpValid = pageDraft.trim() !== '' && Number.isInteger(jumpPageNumber) && jumpPageNumber >= 1 && jumpPageNumber <= totalPages;

  useLayoutEffect(() => {
    if (loading || error) return;
    setPageDraft(String(currentPage));
    if (bodyRef.current) {
      bodyRef.current.scrollTop = 0;
      if (focusPageContent.current) bodyRef.current.focus({ preventScroll: true });
    }
    focusPageContent.current = false;
  }, [currentPage, query, data, loading, error]);

  const goToPage = (nextPage: number) => {
    if (nextPage === currentPage) {
      if (bodyRef.current) {
        bodyRef.current.scrollTop = 0;
        bodyRef.current.focus({ preventScroll: true });
      }
      return;
    }
    focusPageContent.current = true;
    requestPage(nextPage, query);
  };

  return (
    <div
      className="settings-overlay"
      onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}
      onDragOver={(event) => event.stopPropagation()}
      onDrop={(event) => { event.preventDefault(); event.stopPropagation(); }}
    >
      <div
        ref={panelRef}
        className="chunks-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="chunks-modal-title"
      >
        <div className="chunks-modal-header">
          <div className="chunks-modal-title-group">
            <FileMark filename={doc.filename} />
            <div>
              <span className="eyebrow">DOCUMENT CHUNKS</span>
              <h2 id="chunks-modal-title">{doc.filename}</h2>
              <p className="chunks-modal-meta">
                <span>{data?.chunk_count ?? doc.chunk_count} 个片段</span>
                <span>·</span>
                <span>{formatSize(data?.size_bytes ?? doc.size_bytes)}</span>
                {data && <><span>·</span><span>共 {data.total_chars.toLocaleString('zh-CN')} 字</span></>}
                {stats && <><span>·</span><span>平均 {stats.avgChars} 字（{stats.minChars}–{stats.maxChars}）</span></>}
                {stats?.maxPage != null && <><span>·</span><span>共 {stats.maxPage} 页</span></>}
              </p>
            </div>
          </div>
          <button
            ref={closeRef}
            type="button"
            className="icon-button"
            aria-label="关闭片段预览"
            onClick={onClose}
          >
            <X size={18} />
          </button>
        </div>

        {data && data.chunk_count > 0 && (
          <div className="chunks-modal-search">
            <Search size={15} className="chunks-search-icon" aria-hidden="true" />
            <input
              type="search"
              aria-label="筛选文档片段"
              placeholder="在当前文档的片段中搜索关键词或页码…"
              value={filter}
              maxLength={500}
              onChange={(event) => changeFilter(event.target.value)}
            />
            {filter && (
              <button
                type="button"
                className="chunks-search-clear"
                aria-label="清空片段筛选"
                onClick={() => changeFilter('')}
              >
                <X size={14} />
              </button>
            )}
            <span className="chunks-match-count">
              {query && !loading && !error ? `匹配 ${matchedCount} / ${data.chunk_count}` : `共 ${data.chunk_count} 段`}
            </span>
          </div>
        )}

        <div ref={bodyRef} className="chunks-modal-body" role="region" aria-label="文档片段内容" aria-busy={loading} tabIndex={0}>
          {loading && (
            <div className="chunks-loading">
              <LoaderCircle size={18} className="spin" />
              <span>正在加载文档片段…</span>
            </div>
          )}

          {error && (
            <div className="settings-error" role="alert">
              <p>{error.message}</p>
              {error.requestId && <small>请求编号：<code>{error.requestId}</code></small>}
              <button type="button" onClick={() => requestPage(page, query)}>
                <RefreshCw size={13} />重试加载
              </button>
            </div>
          )}

          {!loading && !error && data && matchedCount === 0 && (
            <div className="chunks-empty">
              <FileText size={22} />
              <strong>{query ? '没有匹配的片段' : '暂无可展示的片段'}</strong>
              <p>{query ? '试试更换其他关键词，或清空筛选查看全部内容。' : '该文档尚未生成可检索文本片段。'}</p>
            </div>
          )}

          {!loading && !error && matchedCount > 0 && (
            <div className="chunks-list">
              {pageChunks.map((chunk) => (
                <section className="chunk-item-card" key={chunk.chunk_id}>
                  <div className="chunk-item-header">
                    <div className="chunk-item-badges">
                      <span className="chunk-item-index">#{String(chunk.index + 1).padStart(2, '0')}</span>
                      {chunk.page_number != null && <span className="chunk-item-pill">第 {chunk.page_number} 页</span>}
                      <span className="chunk-item-chars">{chunk.char_count} 字符</span>
                    </div>
                    <CopyButton text={chunk.text} label={`复制第 ${chunk.index + 1} 段片段`} />
                  </div>
                  <p className="chunk-item-text">{highlightMatches(chunk.text, query)}</p>
                </section>
              ))}
            </div>
          )}
        </div>
        {!loading && !error && data && matchedCount > 0 && (
          <nav className="chunks-pagination" aria-label="文档片段分页">
            <span className="chunks-page-range" role="status" aria-live="polite">
              显示第 {pageStart + 1}–{pageStart + pageChunks.length} 段，共 {matchedCount} 段
            </span>
            <div className="chunks-page-controls">
              <button type="button" aria-label="上一页片段" disabled={currentPage === 1} onClick={() => goToPage(currentPage - 1)}>
                <ChevronLeft size={15} />
              </button>
              <span className="chunks-page-number">第 {currentPage} / {totalPages} 页</span>
              <button type="button" aria-label="下一页片段" disabled={currentPage === totalPages} onClick={() => goToPage(currentPage + 1)}>
                <ChevronRight size={15} />
              </button>
              <label className="chunks-page-jump">
                <span>前往</span>
                <input
                  type="number" aria-label="跳转到片段页" min={1} max={totalPages} step={1}
                  value={pageDraft}
                  onChange={(event) => setPageDraft(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') {
                      event.preventDefault();
                      if (jumpValid) goToPage(jumpPageNumber);
                    }
                  }}
                />
              </label>
              <button type="button" disabled={!jumpValid} onClick={() => goToPage(jumpPageNumber)}>跳转</button>
            </div>
          </nav>
        )}
      </div>
    </div>
  );
}
