import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { conversationSessionKey, loadConversationSession, saveConversationSession, type ChatEntry, type ConversationSnapshot } from './conversationSession';

const empty = (): ConversationSnapshot => ({ chat: [], draft: '', selectedDocumentIds: [], inspectedEntryId: null });
const answer = '## 回答\n\n```python\n    print("<tag>")\n```\n';
const entry = (changes: Partial<ChatEntry> = {}): ChatEntry => ({
  id: 'entry-1', question: '问题\n第二行', result: { answer, sources: [{ chunk_id: 'chunk', document_id: 'book', filename: '资料.pdf', page_number: 2, page_end: 4, text: '原文\n  保留缩进', score: 0.8 }] },
  createdAt: '2026-12-07T00:00:00Z', scope: '资料.pdf', status: 'complete', documentIds: ['book'], ...changes,
});
const snapshot = (changes: Partial<ConversationSnapshot> = {}): ConversationSnapshot => ({ ...empty(), chat: [entry()], draft: '未发送草稿\n  缩进', selectedDocumentIds: ['book'], inspectedEntryId: 'entry-1', ...changes });
const store = (value: unknown) => sessionStorage.setItem(conversationSessionKey, JSON.stringify(value));
beforeEach(() => { sessionStorage.clear(); });
afterEach(() => { vi.restoreAllMocks(); });

describe('Current-tab conversation session', () => {
  it('restores exact answers, sources, draft and scope through real session storage', () => {
    expect(saveConversationSession(snapshot())).toBe(true);
    const restored = loadConversationSession();
    expect(restored.issue).toBeNull();
    expect(restored.snapshot.draft).toBe('未发送草稿\n  缩进');
    expect(restored.snapshot.selectedDocumentIds).toEqual(['book']);
    expect(restored.snapshot.inspectedEntryId).toBe('entry-1');
    expect(restored.snapshot.chat[0]).toEqual({ ...entry(), restored: true });
    expect(restored.snapshot.chat[0].result?.answer).toBe(answer);
    expect(localStorage.getItem(conversationSessionKey)).toBeNull();
  });

  it('preserves optional per-entry topK through session storage', () => {
    expect(saveConversationSession(snapshot({ chat: [entry({ topK: 8 })] }))).toBe(true);
    const restored = loadConversationSession();
    expect(restored.issue).toBeNull();
    expect(restored.snapshot.chat[0].topK).toBe(8);
  });

  it('writes only conversation fields and leaves out debug, model settings and extra fields', () => {
    const item = entry();
    Object.assign(item.result!, { debug: { secret: 'candidate-internals' }, api_key: 'credential-example' });
    Object.assign(item.result!.sources[0], { extra: 'source-internals' });
    Object.assign(item, { modelSettings: { key: 'credential-example' }, restored: true });
    const state = snapshot({ chat: [item] });
    Object.assign(state, { extra: 'snapshot-internals' });
    expect(saveConversationSession(state)).toBe(true);
    const raw = sessionStorage.getItem(conversationSessionKey)!;
    for (const hidden of ['candidate-internals', 'credential-example', 'source-internals', 'snapshot-internals', 'modelSettings', 'restored', 'debug']) expect(raw).not.toContain(hidden);
    expect(JSON.parse(raw).schemaVersion).toBe(1);
    expect(loadConversationSession().snapshot.chat[0].result).toEqual({ answer, sources: entry().result!.sources });
  });

  it('restores interrupted requests as stopped and never restores their stale result', () => {
    expect(saveConversationSession(snapshot({ chat: [entry({ status: 'pending' })] }))).toBe(true);
    expect(loadConversationSession().snapshot.chat[0]).toMatchObject({ status: 'stopped', result: null, restored: true });
    expect(saveConversationSession(snapshot({ chat: [entry({ status: 'failed' })] }))).toBe(true);
    expect(loadConversationSession().snapshot.chat[0]).toMatchObject({ status: 'failed', result: null });
  });

  it('returns a fresh empty state when no saved session exists', () => {
    expect(loadConversationSession()).toEqual({ snapshot: empty(), issue: null });
  });

  it('removes only its own saved session for a new empty conversation', () => {
    sessionStorage.setItem('other-tab-setting', 'keep');
    saveConversationSession(snapshot());
    expect(saveConversationSession(empty())).toBe(true);
    expect(sessionStorage.getItem(conversationSessionKey)).toBeNull();
    expect(sessionStorage.getItem('other-tab-setting')).toBe('keep');
    expect(loadConversationSession().snapshot).toEqual(empty());
  });

  it('keeps selected scope even when the saved conversation is empty', () => {
    expect(saveConversationSession({ ...empty(), selectedDocumentIds: ['removed-book'] })).toBe(true);
    expect(loadConversationSession().snapshot.selectedDocumentIds).toEqual(['removed-book']);
  });

  it('deduplicates scope IDs without expanding a missing-document scope', () => {
    store({ schemaVersion: 1, ...snapshot({ selectedDocumentIds: ['removed', 'removed'], chat: [entry({ documentIds: ['removed', 'removed'] })] }) });
    const restored = loadConversationSession();
    expect(restored.issue).toBeNull();
    expect(restored.snapshot.selectedDocumentIds).toEqual(['removed']);
    expect(restored.snapshot.chat[0].documentIds).toEqual(['removed']);
  });

  it.each([
    ['old version', { schemaVersion: 0, ...snapshot() }],
    ['missing selection', { schemaVersion: 1, ...snapshot(), selectedDocumentIds: undefined }],
    ['scope is not IDs', { schemaVersion: 1, ...snapshot(), selectedDocumentIds: ['book', 3] }],
    ['empty ID', { schemaVersion: 1, ...snapshot(), selectedDocumentIds: [' '] }],
    ['overlong ID', { schemaVersion: 1, ...snapshot(), selectedDocumentIds: ['x'.repeat(129)] }],
    ['too many IDs', { schemaVersion: 1, ...snapshot(), selectedDocumentIds: Array.from({ length: 101 }, (_, i) => String(i)) }],
    ['duplicate entry ID', { schemaVersion: 1, ...snapshot(), chat: [entry(), entry()] }],
    ['bad timestamp', { schemaVersion: 1, ...snapshot(), chat: [entry({ createdAt: 'not-a-date' })] }],
    ['empty question', { schemaVersion: 1, ...snapshot(), chat: [entry({ question: '  ' })] }],
    ['non-string status', { schemaVersion: 1, ...snapshot(), chat: [{ ...entry(), status: ['complete'] }] }],
    ['missing per-question scope ID', { schemaVersion: 1, ...snapshot(), chat: [entry({ documentIds: [] })] }],
    ['completed without answer', { schemaVersion: 1, ...snapshot(), chat: [entry({ result: null })] }],
    ['bad source page', { schemaVersion: 1, ...snapshot(), chat: [entry({ result: { answer, sources: [{ ...entry().result!.sources[0], page_number: -1 }] } })] }],
    ['reversed page range', { schemaVersion: 1, ...snapshot(), chat: [entry({ result: { answer, sources: [{ ...entry().result!.sources[0], page_end: 1 }] } })] }],
    ['zero topK', { schemaVersion: 1, ...snapshot(), chat: [entry({ topK: 0 })] }],
    ['excessive topK', { schemaVersion: 1, ...snapshot(), chat: [entry({ topK: 21 })] }],
    ['fractional topK', { schemaVersion: 1, ...snapshot(), chat: [entry({ topK: 3.5 })] }],
    ['string topK', { schemaVersion: 1, ...snapshot(), chat: [{ ...entry(), topK: '8' }] }],
  ])('rejects the entire %s snapshot on repeated reads, then clears it on saving the new conversation', (_label, invalid) => {
    store(invalid);
    sessionStorage.setItem('other-data', 'keep');
    expect(loadConversationSession()).toEqual({ snapshot: empty(), issue: 'invalid' });
    expect(loadConversationSession()).toEqual({ snapshot: empty(), issue: 'invalid' });
    expect(sessionStorage.getItem(conversationSessionKey)).not.toBeNull();
    expect(saveConversationSession(empty())).toBe(true);
    expect(sessionStorage.getItem(conversationSessionKey)).toBeNull();
    expect(sessionStorage.getItem('other-data')).toBe('keep');
  });

  it('rejects malformed JSON and excessive saved content', () => {
    sessionStorage.setItem(conversationSessionKey, '{');
    expect(loadConversationSession().issue).toBe('invalid');
    sessionStorage.setItem(conversationSessionKey, ' '.repeat(4 * 1024 * 1024 + 1));
    expect(loadConversationSession().issue).toBe('invalid');
  });

  it('does not silently trim excessive content or restore the older session after a save failure', () => {
    saveConversationSession(snapshot());
    sessionStorage.setItem('other-data', 'keep');
    expect(saveConversationSession(snapshot({ draft: '草'.repeat(4 * 1024 * 1024) }))).toBe(false);
    expect(sessionStorage.getItem(conversationSessionKey)).toBeNull();
    expect(sessionStorage.getItem('other-data')).toBe('keep');
  });

  it('ignores an inspected ID that is not part of the saved conversation', () => {
    store({ schemaVersion: 1, ...snapshot({ inspectedEntryId: 'missing-entry' }) });
    expect(loadConversationSession().snapshot.inspectedEntryId).toBeNull();
  });

  it('handles storage getters and reads that throw', () => {
    const getter = vi.spyOn(window, 'sessionStorage', 'get').mockImplementation(() => { throw new DOMException('Blocked', 'SecurityError'); });
    expect(loadConversationSession()).toEqual({ snapshot: empty(), issue: 'unavailable' });
    expect(saveConversationSession(snapshot())).toBe(false);
    getter.mockRestore();
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('Unavailable'); });
    expect(loadConversationSession()).toEqual({ snapshot: empty(), issue: 'unavailable' });
  });

  it('removes a stale snapshot after a quota failure and tolerates cleanup failures', () => {
    saveConversationSession(snapshot());
    const originalRemove = Storage.prototype.removeItem;
    const remove = vi.spyOn(Storage.prototype, 'removeItem');
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new DOMException('Full', 'QuotaExceededError'); });
    expect(saveConversationSession(snapshot({ draft: '新草稿' }))).toBe(false);
    expect(remove).toHaveBeenCalledWith(conversationSessionKey);
    expect(sessionStorage.getItem(conversationSessionKey)).toBeNull();
    remove.mockImplementation(() => { throw new Error('Denied'); });
    expect(saveConversationSession(snapshot())).toBe(false);
    remove.mockImplementation(originalRemove);
  });

  it('rejects non-finite source scores before JSON can convert them to null', () => {
    const item = entry({ result: { answer, sources: [{ ...entry().result!.sources[0], score: Number.NaN }] } });
    expect(saveConversationSession(snapshot({ chat: [item] }))).toBe(false);
  });
});
