import { afterEach, describe, expect, it, vi } from 'vitest';
import { selectConversationHistory, validateConversationHistory } from './conversationHistory';
import { loadConversationSession, saveConversationSession, type ChatEntry } from './conversationSession';

afterEach(() => { vi.restoreAllMocks(); });

function entry(question: string, changes: Partial<ChatEntry> = {}): ChatEntry {
  return {
    id: question, question, createdAt: '2026-12-07T00:00:00Z', scope: '全部资料', status: 'complete',
    result: { answer: `${question}的回答`, sources: [{ chunk_id: 'source', document_id: 'book', filename: 'book.md', page_number: null, score: 0.8, text: '原文' }] },
    ...changes,
  };
}

describe('Conversation history selection', () => {
  it('keeps the latest three evidence-backed rounds in chronological order and copies their text', () => {
    const entries = ['一', '二', '三', '四'].map((question) => entry(question));
    const selected = selectConversationHistory(entries);
    expect(selected.history.map((turn) => turn.question)).toEqual(['二', '三', '四']);
    entries[3].result!.answer = '改变后的回答';
    expect(selected.history[2].answer).toBe('四的回答');
    expect(selected.limited).toBe(false);
  });

  it('compares document scopes as sets and treats all-documents as a distinct scope', () => {
    expect(selectConversationHistory([entry('问题', { documentIds: ['b', 'a', 'a'] })], ['a', 'b']).history).toHaveLength(1);
    expect(selectConversationHistory([entry('问题', { documentIds: ['a'] })]).history).toEqual([]);
    expect(selectConversationHistory([entry('问题')], ['a']).history).toEqual([]);
  });

  it('does not resurrect older scope A context across a scope B question, including a failed question', () => {
    const a = entry('旧 A', { documentIds: ['a'] });
    const b = entry('B', { documentIds: ['b'], status: 'failed', result: null });
    expect(selectConversationHistory([a, b], ['a']).history).toEqual([]);
    const latest = entry('新 A', { documentIds: ['a'] });
    expect(selectConversationHistory([a, b, latest], ['a']).history.map((turn) => turn.question)).toEqual(['新 A']);
  });

  it('excludes unfinished answers without sending sources or debug', () => {
    const selected = selectConversationHistory([
      entry('有效'), entry('失败', { status: 'failed', result: null }), entry('停止', { status: 'stopped', result: null }),
      entry('等待', { status: 'pending', result: null }),
    ]);
    expect(selected.history).toEqual([{ question: '有效', answer: '有效的回答' }]);
  });

  it.each([
    { answer: '当前资料没有找到对应内容', sources: [] },
    { ...entry('空回答').result!, answer: '  ' },
    null,
  ])('stops at a completed unavailable answer instead of reviving the previous topic: %j', (result) => {
    const entries = [entry('BM25'), entry('量子纠错', { result })];
    expect(selectConversationHistory(entries)).toEqual({ history: [], limited: false, unavailable: true });
    entries.push(entry('新的有效主题'));
    expect(selectConversationHistory(entries)).toEqual({
      history: [{ question: '新的有效主题', answer: '新的有效主题的回答' }], limited: false, unavailable: true,
    });
  });

  it('stops at the nearest oversized round instead of substituting an older topic', () => {
    const tooLong = entry('最近问题', { result: { ...entry('最近问题').result!, answer: '字'.repeat(8001) } });
    expect(selectConversationHistory([entry('旧主题'), tooLong])).toEqual({ history: [], limited: true, unavailable: false });
  });

  it('retains complete recent rounds and stops at the combined budget without truncating them', () => {
    const makeLong = (question: string) => entry(question, { result: { ...entry(question).result!, answer: '字'.repeat(7000) } });
    const recent = makeLong('新主题');
    const result = selectConversationHistory([entry('最早主题'), makeLong('较近主题'), recent]);
    expect(result.history).toEqual([{ question: recent.question, answer: recent.result!.answer }]);
    expect(result.limited).toBe(true);
  });

  it('counts Unicode code points consistently with the backend', () => {
    const question = '😀'.repeat(4000);
    const answer = '😀'.repeat(8000);
    const selected = selectConversationHistory([entry(question, { result: { ...entry('x').result!, answer } })]);
    expect(selected).toEqual({ history: [{ question, answer }], limited: false, unavailable: false });
    expect(validateConversationHistory(selected.history)).toEqual(selected.history);
  });
});

describe('Conversation history storage whitelist', () => {
  it('restores the exact pending request history as stopped and strips unrelated history fields', () => {
    const history = [{ question: '原问题\n保留换行', answer: '原回答 [1]', api_key: 'should-not-store', sources: ['old-source'] }];
    expect(saveConversationSession({ chat: [entry('追问', { status: 'pending', result: null, history })], draft: '', selectedDocumentIds: [], inspectedEntryId: null })).toBe(true);
    expect(loadConversationSession().snapshot.chat[0]).toMatchObject({
      status: 'stopped', history: [{ question: '原问题\n保留换行', answer: '原回答 [1]' }],
    });
    expect(JSON.stringify(loadConversationSession())).not.toContain('should-not-store');
    expect(JSON.stringify(loadConversationSession())).not.toContain('old-source');
  });

  it.each([
    null, {}, [{ question: '', answer: '答案' }], [{ question: '问题', answer: '  ' }],
    [{ question: '问'.repeat(4001), answer: '答案' }], [{ question: '问题', answer: '答'.repeat(8001) }],
    Array.from({ length: 4 }, () => ({ question: '问题', answer: '答案' })),
    [{ question: '问'.repeat(4000), answer: '答'.repeat(8000) }, { question: '问题', answer: '答案' }],
  ])('rejects malformed or over-budget history: %j', (value) => {
    expect(() => validateConversationHistory(value)).toThrow();
  });
});
