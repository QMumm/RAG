import { memo, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown, ChevronDown, ChevronLeft, ChevronRight, CircleHelp, File, FlaskConical,
  LoaderCircle, Search, X,
} from 'lucide-react';
import type { RetrievalDebug, StageCandidate } from './api';
import type { ChatEntry } from './conversationSession';

const stageMeta = [
  { id: 'bm25', name: '关键词召回', tag: 'BM25', color: 'violet', description: '按词项匹配和词频排序' },
  { id: 'vector', name: '语义召回', tag: 'VECTOR', color: 'blue', description: '按向量距离寻找语义相关片段' },
  { id: 'rrf', name: '排名融合', tag: 'RRF', color: 'amber', description: '融合不同召回器的候选名次' },
  { id: 'rerank', name: '精排相关性', tag: 'RERANK', color: 'green', description: '模型重新评估问题与片段的相关度' },
] as const;

function stageScoreRatio(
  candidate: StageCandidate,
  scoreRange: { min: number; max: number } | null,
): number {
  if (candidate.score == null || !Number.isFinite(candidate.score)) return 0;
  const isDistance = candidate.score_label?.toLowerCase().includes('distance') ?? false;
  if (!scoreRange) return 0;
  if (isDistance) {
    // Cosine distance: 0 is exact match, 1+ is distant.
    return Math.max(0.08, Math.min(1, 1 - Math.max(0, candidate.score) / Math.max(1, scoreRange.max)));
  }
  const { min, max } = scoreRange;
  if (max === min) return max > 0 ? 1 : 0.45;
  if (min >= 0) return Math.max(0.1, candidate.score / max);
  return Math.max(0.1, (candidate.score - min) / (max - min));
}

export const RetrievalInspector = memo(function RetrievalInspector({
  activePanel,
  currentEntry,
  debug,
  expandedStages,
  onToggleStage,
  onClose,
}: {
  activePanel: 'library' | 'chat' | 'inspect';
  currentEntry: ChatEntry | undefined;
  debug: RetrievalDebug | null;
  expandedStages: string[];
  onToggleStage: (stage: string) => void;
  onClose: () => void;
}) {
  const isPending = currentEntry?.status === 'pending';
  const totalCandidates = useMemo(
    () => (debug ? new Set(Object.values(debug.stages).flat().map((candidate) => candidate.chunk_id)).size : 0),
    [debug],
  );
  const timings = debug?.timings_ms ?? { bm25: 0, vector: 0, rrf: 0, rerank: 0, generation: 0, total: 0 };
  const candidateCounts = debug?.candidate_counts ?? { bm25: 0, vector: 0, rrf: 0, rerank: 0, final: 0 };

  const timingSegments = useMemo(() => {
    if (!debug) return [];
    const raw = [
      ...(timings.query_rewrite != null && timings.query_rewrite > 0
        ? [{ id: 'rewrite', label: '改写', ms: timings.query_rewrite, color: 'slate' }] : []),
      { id: 'bm25', label: 'BM25', ms: timings.bm25, color: 'violet' },
      { id: 'vector', label: '向量', ms: timings.vector, color: 'blue' },
      { id: 'rrf', label: 'RRF', ms: timings.rrf, color: 'amber' },
      ...(debug.rerank_enabled ? [{ id: 'rerank', label: '重排', ms: timings.rerank, color: 'green' }] : []),
      ...(!isPending || timings.generation > 0
        ? [{ id: 'generation', label: '生成', ms: timings.generation, color: 'accent' }] : []),
    ];
    const sum = raw.reduce((acc, item) => acc + Math.max(0, item.ms), 0) || 1;
    return raw.map((item) => ({ ...item, pct: Math.max(item.ms > 0 ? 3 : 0, (item.ms / sum) * 100) }));
  }, [debug, timings, isPending]);

  return (
    <aside id="panel-inspect" role="tabpanel" className={`inspect-panel panel-surface mobile-${activePanel}`} aria-label="RAG 检索流程检查">
      <div className="inspect-heading">
        <div>
          <span className="eyebrow">RETRIEVAL TRACE</span>
          <h2>检索链路</h2>
        </div>
        <button type="button" className="icon-button" aria-label="关闭检索链路" onClick={onClose}>
          <X size={16} />
        </button>
      </div>
      {currentEntry && <p className="inspect-question" aria-label="当前检查的问题" title={currentEntry.question}>{currentEntry.question}</p>}
      {debug?.query_context && (
        <details className="query-context">
          <summary>本次检索问题</summary>
          <p>{debug.query_context.retrieval_question}</p>
          <small>结合前 {debug.query_context.history_turns} 轮问答</small>
        </details>
      )}
      <div className="pipeline-caption">
        <span className="pipeline-live"><span />{currentEntry ? (isPending ? '实时检索' : '本次查询') : 'RAG PIPELINE'}</span>
        <span className="pipeline-count">{currentEntry ? `${totalCandidates} 个候选` : '4 步检索'}</span>
      </div>

      {!currentEntry ? (
        <div className="inspect-empty">
          <div className="inspect-empty-icon"><Search size={20} /></div>
          <strong>每个答案，都有迹可循</strong>
          <p>提出一个问题，查看关键词召回、语义召回、RRF 融合排名与精排打分的完整链路。</p>
          <div className="inspect-legend">
            <span><i className="legend-dot legend-violet" />召回</span>
            <span><i className="legend-dot legend-amber" />融合</span>
            <span><i className="legend-dot legend-green" />精排</span>
          </div>
        </div>
      ) : isPending && !debug ? (
        <div className="debug-unavailable">
          <LoaderCircle size={20} className="spin" />
          <strong>正在检索并生成回答</strong>
          <p>完成后可查看本次查询的候选与耗时。</p>
        </div>
      ) : !debug ? (
        <div className="debug-unavailable">
          <CircleHelp size={20} />
          <strong>{currentEntry.restored ? '这条回答已从本页会话恢复' : '当前回答没有检索调试数据'}</strong>
          <p>{currentEntry.restored ? '回答正文和引用已保留。再次提问可查看新的检索链路。' : '请确认 API 已启用阶段候选调试响应。'}</p>
        </div>
      ) : (
        <div className="stage-list">
          {stageMeta.map((stage, index) => {
            const candidates = debug.stages[stage.id as keyof RetrievalDebug['stages']] ?? [];
            const skipped = stage.id === 'rerank' && !debug.rerank_enabled;
            const isOpen = expandedStages.includes(stage.id);
            return (
              <section className={`stage-card stage-${stage.color}${skipped ? ' stage-skipped' : ''}${isOpen ? ' stage-open' : ''}`} key={stage.id}>
                <button className="stage-toggle" onClick={() => onToggleStage(stage.id)} aria-expanded={isOpen} aria-label={`${stage.name} ${stage.tag}`}>
                  <span className="stage-index">0{index + 1}</span>
                  <span className="stage-rail"><i /></span>
                  <span className="stage-main">
                    <span className="stage-title-line">
                      <strong>{stage.name}</strong>
                      <span className="stage-tag">{stage.tag}</span>
                    </span>
                    <small>{skipped ? '当前未启用，沿用 RRF 排序' : stage.description}</small>
                  </span>
                  <span className="stage-count">{skipped ? '跳过' : candidates.length}<ChevronDown size={15} /></span>
                </button>
                {isOpen && (
                  <div className="candidate-list">
                    {skipped ? (
                      <div className="stage-empty">
                        <span className="skipped-mark"><ArrowDown size={14} /></span>
                        <span>没有配置重排模型。<br />最终引用沿用 RRF 的结果。</span>
                      </div>
                    ) : candidates.length === 0 ? (
                      <div className="stage-empty">
                        <span className="empty-rank">—</span>
                        <span>这一步没有召回候选。</span>
                      </div>
                    ) : (
                      <CandidatePages candidates={candidates} stageId={stage.id} stageName={stage.name}
                        key={`${currentEntry.id}:${stage.id}`} />
                    )}
                  </div>
                )}
              </section>
            );
          })}
        </div>
      )}

      {debug && (
        <div className="pipeline-metrics" aria-label="检索耗时与候选统计">
          <div className="metrics-heading">
            <span>{isPending ? '检索已完成' : '本次查询统计'}</span>
            <strong>{timings.total.toFixed(1)} ms</strong>
          </div>
          {timingSegments.length > 0 && (
            <div className="timing-bar" aria-hidden="true">
              {timingSegments.map((segment) => (
                segment.ms > 0 ? (
                  <span
                    key={segment.id}
                    className={`timing-segment is-${segment.color}`}
                    style={{ width: `${segment.pct}%` }}
                    title={`${segment.label}: ${segment.ms.toFixed(1)} ms`}
                  />
                ) : null
              ))}
            </div>
          )}
          <div className="metrics-grid">
            {timings.query_rewrite != null && (
              <span><span className="metric-label"><i className="metric-dot is-slate" />改写</span><b>{timings.query_rewrite.toFixed(1)} ms</b></span>
            )}
            <span><span className="metric-label"><i className="metric-dot is-violet" />BM25</span><b>{timings.bm25.toFixed(1)} ms</b></span>
            <span><span className="metric-label"><i className="metric-dot is-blue" />向量</span><b>{timings.vector.toFixed(1)} ms</b></span>
            <span><span className="metric-label"><i className="metric-dot is-amber" />RRF</span><b>{timings.rrf.toFixed(1)} ms</b></span>
            <span><span className="metric-label"><i className="metric-dot is-green" />重排</span><b>{debug.rerank_enabled ? `${timings.rerank.toFixed(1)} ms` : '未启用'}</b></span>
            <span><span className="metric-label"><i className="metric-dot is-accent" />生成</span><b>{isPending && timings.generation === 0 ? '生成中…' : `${timings.generation.toFixed(1)} ms`}</b></span>
          </div>
          <small>候选：BM25 {candidateCounts.bm25} / 向量 {candidateCounts.vector} / RRF {candidateCounts.rrf} / 重排 {candidateCounts.rerank}，最终引用 {candidateCounts.final}</small>
        </div>
      )}

      <div className="inspect-footer">
        <div className="inspector-note-icon"><FlaskConical size={15} /></div>
        <p><strong>检查检索过程</strong><br />对照候选排名与引用原文，判断问题出在召回、融合还是生成。</p>
      </div>
    </aside>
  );
});

const candidatesPerPage = 8;

function CandidatePages({ candidates, stageId, stageName }: {
  candidates: StageCandidate[];
  stageId: string;
  stageName: string;
}) {
  const [page, setPage] = useState(0);
  const pageRef = useRef<HTMLDivElement>(null);
  const focusNextPage = useRef(false);
  const lastPage = Math.max(0, Math.ceil(candidates.length / candidatesPerPage) - 1);
  const currentPage = Math.min(page, lastPage);
  const start = currentPage * candidatesPerPage;
  const visible = candidates.slice(start, start + candidatesPerPage);
  const scoreRange = useMemo(() => {
    let min = Infinity;
    let max = -Infinity;
    for (const candidate of candidates) {
      if (candidate.score == null || !Number.isFinite(candidate.score)) continue;
      min = Math.min(min, candidate.score);
      max = Math.max(max, candidate.score);
    }
    return Number.isFinite(min) ? { min, max } : null;
  }, [candidates]);

  useLayoutEffect(() => {
    if (focusNextPage.current) {
      pageRef.current?.querySelector<HTMLButtonElement>('.candidate-toggle')?.focus();
      focusNextPage.current = false;
    }
  }, [currentPage]);

  const goToPage = (nextPage: number) => {
    focusNextPage.current = true;
    setPage(nextPage);
  };

  return (
    <div ref={pageRef} className="candidate-page">
      {visible.map((candidate) => (
        <CandidateCard candidate={candidate} ratio={stageScoreRatio(candidate, scoreRange)}
          stageId={stageId} key={candidate.chunk_id} />
      ))}
      {candidates.length > candidatesPerPage && (
        <nav className="candidate-pagination" aria-label={`${stageName}候选分页`}>
          <span role="status" aria-live="polite" aria-label={`${stageName}候选范围`}>
            第 {start + 1}–{start + visible.length} 项 / 共 {candidates.length} 项
          </span>
          <div>
            <button type="button" aria-label={`上一页${stageName}候选`}
              disabled={currentPage === 0} onClick={() => goToPage(currentPage - 1)}>
              <ChevronLeft size={14} />
            </button>
            <button type="button" aria-label={`下一页${stageName}候选`}
              disabled={currentPage === lastPage} onClick={() => goToPage(currentPage + 1)}>
              <ChevronRight size={14} />
            </button>
          </div>
        </nav>
      )}
    </div>
  );
}

function CandidateCard({ candidate, ratio, stageId }: {
  candidate: StageCandidate;
  ratio: number;
  stageId: string;
}) {
  const [expanded, setExpanded] = useState(false);
  const score = candidate.score == null ? '—' : candidate.score.toFixed(3);
  const isTruncated = candidate.text.length > 112;
  const preview = isTruncated ? `${candidate.text.slice(0, 112).trimEnd()}…` : candidate.text;
  const rankDelta = stageId === 'rerank' && candidate.rrf_rank != null ? candidate.rrf_rank - candidate.rank : null;

  return (
    <div className={`candidate-card${expanded ? ' candidate-expanded' : ''}`}>
      <button
        type="button"
        className="candidate-toggle"
        onClick={() => setExpanded((value) => !value)}
        aria-expanded={expanded}
        title={candidate.score_label ? `${candidate.score_label}: ${score}` : undefined}
      >
        <span className="candidate-rank">{String(candidate.rank).padStart(2, '0')}</span>
        <span className="candidate-copy">
          <span className="candidate-source">
            <File size={12} />
            <span className="candidate-filename">{candidate.filename}{candidate.page_number ? ` · p.${candidate.page_number}` : ''}</span>
            {isTruncated && (
              <span className="candidate-expand-icon" aria-hidden="true">
                {expanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
              </span>
            )}
          </span>
          {(candidate.bm25_rank != null || candidate.vector_rank != null || rankDelta != null) && (
            <span className="candidate-provenance">
              {candidate.bm25_rank != null && <span className="provenance-pill is-bm25">BM25 #{candidate.bm25_rank}</span>}
              {candidate.vector_rank != null && <span className="provenance-pill is-vector">向量 #{candidate.vector_rank}</span>}
              {rankDelta != null && rankDelta !== 0 && (
                <span className={`provenance-pill ${rankDelta > 0 ? 'is-up' : 'is-down'}`}>
                  {rankDelta > 0 ? `↑${rankDelta}` : `↓${Math.abs(rankDelta)}`}
                </span>
              )}
            </span>
          )}
          <span className="candidate-preview">{expanded ? candidate.text : preview}</span>
          {ratio > 0 && (
            <span className="candidate-score-track" aria-hidden="true">
              <span className="candidate-score-fill" style={{ width: `${Math.round(ratio * 100)}%` }} />
            </span>
          )}
        </span>
        <span className="candidate-score">
          <small>{candidate.score_label?.includes('distance') ? 'DIST' : (candidate.score_label ?? 'SCORE')}</small>
          <strong>{score}</strong>
        </span>
      </button>
    </div>
  );
}
