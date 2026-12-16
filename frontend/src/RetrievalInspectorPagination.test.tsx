import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { RetrievalInspector } from './RetrievalInspector';
import type { RetrievalDebug, StageCandidate } from './api';
import type { ChatEntry } from './conversationSession';

afterEach(cleanup);

function candidates(stage: string, count: number): StageCandidate[] {
  return Array.from({ length: count }, (_, index) => ({
    rank: index + 1, chunk_id: `${stage}-${index}`, filename: 'book.pdf',
    page_number: index + 1, text: `${stage} 排名 ${index + 1} 的依据`,
    score: 1 / (index + 1), score_label: stage,
    ...(stage === 'RRF' ? { bm25_rank: index + 1, vector_rank: count - index } : {}),
  }));
}

const debug: RetrievalDebug = {
  stages: { bm25: candidates('BM25', 9), vector: [], rrf: candidates('RRF', 17), rerank: [] },
  rerank_enabled: false,
  timings_ms: { bm25: 1, vector: 2, rrf: 1, rerank: 0, generation: 10, total: 14 },
  candidate_counts: { bm25: 9, vector: 0, rrf: 17, rerank: 0, final: 5 },
};

function entry(id: string): ChatEntry {
  return {
    id, question: `${id}的问题`, result: { answer: '回答', sources: [], debug },
    createdAt: '2026-12-10T00:00:00Z', scope: '全部资料', status: 'complete',
  };
}

function inspector(currentEntry = entry('first'), expandedStages = ['bm25', 'rrf']) {
  return <RetrievalInspector activePanel="inspect" currentEntry={currentEntry} debug={debug}
    expandedStages={expandedStages} onToggleStage={vi.fn()} onClose={vi.fn()} />;
}

describe('Retrieval candidate browsing', () => {
  it('reaches every ranked candidate and preserves rank, provenance and full text', async () => {
    const user = userEvent.setup();
    render(inspector());
    expect(screen.getByText('RRF 排名 8 的依据')).toBeInTheDocument();
    expect(screen.queryByText('RRF 排名 9 的依据')).not.toBeInTheDocument();
    const pages = screen.getByRole('navigation', { name: '排名融合候选分页' });
    expect(within(pages).getByRole('button', { name: '上一页排名融合候选' })).toBeDisabled();

    await user.click(within(pages).getByRole('button', { name: '下一页排名融合候选' }));
    expect(screen.getByText('RRF 排名 9 的依据')).toBeInTheDocument();
    expect(screen.queryByText('RRF 排名 1 的依据')).not.toBeInTheDocument();
    expect(screen.getByRole('status', { name: '排名融合候选范围' })).toHaveTextContent('第 9–16 项 / 共 17 项');
    const ninth = screen.getByText('RRF 排名 9 的依据').closest('button')!;
    expect(within(ninth).getByText('BM25 #9')).toBeInTheDocument();
    expect(within(ninth).getByText('向量 #9')).toBeInTheDocument();
    expect(ninth.querySelector('.candidate-score-fill')).toHaveStyle({ width: '11%' });
    expect(ninth).toHaveFocus();

    await user.click(within(pages).getByRole('button', { name: '下一页排名融合候选' }));
    expect(screen.getByText('RRF 排名 17 的依据')).toBeInTheDocument();
    expect(within(pages).getByRole('button', { name: '下一页排名融合候选' })).toBeDisabled();
    expect(screen.getByRole('status', { name: '排名融合候选范围' })).toHaveTextContent('第 17–17 项 / 共 17 项');
    await user.click(within(pages).getByRole('button', { name: '上一页排名融合候选' }));
    expect(screen.getByText('RRF 排名 9 的依据')).toBeInTheDocument();
  });

  it('keeps stage pages independent and resets them when inspecting another question', async () => {
    const user = userEvent.setup();
    const view = render(inspector());
    await user.click(screen.getByRole('button', { name: '下一页排名融合候选' }));
    expect(screen.getByText('BM25 排名 1 的依据')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '下一页关键词召回候选' }));
    expect(screen.getByText('BM25 排名 9 的依据')).toBeInTheDocument();
    expect(screen.getByText('RRF 排名 9 的依据')).toBeInTheDocument();

    // Streaming completion may replace the debug object for the same question.
    view.rerender(<RetrievalInspector activePanel="inspect" currentEntry={entry('first')}
      debug={{ ...debug }} expandedStages={['bm25', 'rrf']} onToggleStage={vi.fn()} onClose={vi.fn()} />);
    expect(screen.getByText('RRF 排名 9 的依据')).toBeInTheDocument();
    view.rerender(inspector(entry('second')));
    expect(screen.getByText('BM25 排名 1 的依据')).toBeInTheDocument();
    expect(screen.getByText('RRF 排名 1 的依据')).toBeInTheDocument();
    expect(screen.queryByText('RRF 排名 9 的依据')).not.toBeInTheDocument();
  });

  it('keeps a very large score list bounded to eight rendered cards', () => {
    const manyCandidates = candidates('RRF', 150000);
    const largeDebug: RetrievalDebug = {
      ...debug,
      stages: { bm25: [], vector: [], rrf: manyCandidates, rerank: [] },
      candidate_counts: { bm25: 0, vector: 0, rrf: manyCandidates.length, rerank: 0, final: 0 },
    };
    render(<RetrievalInspector activePanel="inspect" currentEntry={entry('large')}
      debug={largeDebug} expandedStages={['rrf']} onToggleStage={vi.fn()} onClose={vi.fn()} />);

    expect(screen.getByText('RRF 排名 1 的依据')).toBeInTheDocument();
    expect(screen.getByText('RRF 排名 8 的依据')).toBeInTheDocument();
    expect(screen.queryByText('RRF 排名 9 的依据')).not.toBeInTheDocument();
    expect(screen.getByRole('status', { name: '排名融合候选范围' })).toHaveTextContent('第 1–8 项 / 共 150000 项');
  });

  it('expands the complete text of a candidate beyond the first page', async () => {
    const user = userEvent.setup();
    const longText = '需要完整核对的原始证据。'.repeat(20) + '末尾结论';
    const stage = candidates('RRF', 9);
    stage[8] = { ...stage[8], text: longText };
    render(<RetrievalInspector activePanel="inspect" currentEntry={entry('long')}
      debug={{ ...debug, stages: { ...debug.stages, rrf: stage } }}
      expandedStages={['rrf']} onToggleStage={vi.fn()} onClose={vi.fn()} />);

    await user.click(screen.getByRole('button', { name: '下一页排名融合候选' }));
    expect(screen.queryByText(longText)).not.toBeInTheDocument();
    const candidate = screen.getByRole('button', { name: /需要完整核对/ });
    await user.click(candidate);
    expect(screen.getByText(longText)).toBeInTheDocument();
    expect(candidate).toHaveAttribute('aria-expanded', 'true');
  });
});
