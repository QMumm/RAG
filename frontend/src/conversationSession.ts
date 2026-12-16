import type { Citation, QueryResult } from './api';
import { validateConversationHistory, type ConversationTurn } from './conversationHistory';

export type ChatEntry = {
  id: string; question: string; result: QueryResult | null; createdAt: string; scope: string;
  status: 'pending' | 'complete' | 'failed' | 'stopped'; documentIds?: string[]; restored?: boolean; history?: ConversationTurn[]; topK?: number;
};
export type ConversationSnapshot = {
  chat: ChatEntry[]; draft: string; selectedDocumentIds: string[]; inspectedEntryId: string | null;
};
const apiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';
export const conversationSessionKey = `rag-conversation-session:v1:${encodeURIComponent(apiBase || 'same-origin')}`;
// Web Storage stores UTF-16 strings; leave room below the usual 5 MiB quota.
const maxSnapshotCharacters = 2 * 1024 * 1024;

function emptySnapshot(): ConversationSnapshot {
  return { chat: [], draft: '', selectedDocumentIds: [], inspectedEntryId: null };
}

function record(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid record');
  return value as Record<string, unknown>;
}

function string(value: unknown, nonempty = false): string {
  if (typeof value !== 'string' || (nonempty && !value.trim())) throw new Error('Invalid text');
  return value;
}

function documentId(value: unknown): string {
  const id = string(value, true);
  if (id.length > 128 || id !== id.trim()) throw new Error('Invalid document ID');
  return id;
}

function documentIds(value: unknown, allowEmpty: boolean): string[] {
  if (!Array.isArray(value) || value.length > 100 || (!allowEmpty && value.length === 0)) throw new Error('Invalid scope');
  return [...new Set(value.map(documentId))];
}

function page(value: unknown): number | null {
  if (value === null) return null;
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) throw new Error('Invalid page');
  return value;
}

function topK(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1 || value > 20) throw new Error('Invalid top_k');
  return value;
}

function citation(value: unknown): Citation {
  const source = record(value);
  const pageNumber = page(source.page_number);
  const pageEnd = source.page_end === undefined ? undefined : page(source.page_end);
  if (pageEnd != null && (pageNumber === null || pageEnd < pageNumber)) throw new Error('Invalid page range');
  if (source.score !== null && (typeof source.score !== 'number' || !Number.isFinite(source.score))) throw new Error('Invalid score');
  return {
    chunk_id: string(source.chunk_id, true), document_id: documentId(source.document_id),
    filename: string(source.filename, true), page_number: pageNumber,
    ...(pageEnd === undefined ? {} : { page_end: pageEnd }),
    text: string(source.text), score: source.score as number | null,
  };
}

function chatEntry(value: unknown): ChatEntry {
  const item = record(value);
  if (typeof item.status !== 'string' || !['pending', 'complete', 'failed', 'stopped'].includes(item.status)) throw new Error('Invalid answer status');
  const status = item.status as ChatEntry['status'];
  const createdAt = string(item.createdAt);
  if (!Number.isFinite(Date.parse(createdAt))) throw new Error('Invalid timestamp');
  let result: QueryResult | null = null;
  if (status === 'complete') {
    const reply = record(item.result);
    if (!Array.isArray(reply.sources)) throw new Error('Invalid sources');
    result = { answer: string(reply.answer), sources: reply.sources.map(citation) };
  }
  return {
    id: string(item.id, true), question: string(item.question, true), result, createdAt,
    scope: string(item.scope), status,
    ...(item.documentIds === undefined ? {} : { documentIds: documentIds(item.documentIds, false) }),
    ...(item.history === undefined ? {} : { history: validateConversationHistory(item.history) }),
    ...(item.topK === undefined ? {} : { topK: topK(item.topK) }),
  };
}

function snapshot(value: unknown): ConversationSnapshot {
  const saved = record(value);
  if (!Array.isArray(saved.chat)) throw new Error('Invalid conversation');
  const chat = saved.chat.map(chatEntry);
  const ids = new Set(chat.map((item) => item.id));
  if (ids.size !== chat.length) throw new Error('Duplicate message IDs');
  if (saved.inspectedEntryId !== null && typeof saved.inspectedEntryId !== 'string') throw new Error('Invalid inspected message');
  return {
    chat, draft: string(saved.draft), selectedDocumentIds: documentIds(saved.selectedDocumentIds, true),
    inspectedEntryId: typeof saved.inspectedEntryId === 'string' && ids.has(saved.inspectedEntryId) ? saved.inspectedEntryId : null,
  };
}

function discard(storage: Storage | undefined): void {
  try { storage?.removeItem(conversationSessionKey); } catch { /* Storage may also reject cleanup. */ }
}

export function loadConversationSession(): { snapshot: ConversationSnapshot; issue: 'unavailable' | 'invalid' | null } {
  let storage: Storage;
  let raw: string | null;
  try {
    storage = window.sessionStorage;
    raw = storage.getItem(conversationSessionKey);
  } catch {
    return { snapshot: emptySnapshot(), issue: 'unavailable' };
  }
  if (raw === null) return { snapshot: emptySnapshot(), issue: null };
  try {
    if (raw.length > maxSnapshotCharacters) throw new Error('Snapshot exceeds storage budget');
    const saved = record(JSON.parse(raw));
    if (saved.schemaVersion !== 1) throw new Error('Unsupported session version');
    const restored = snapshot(saved);
    restored.chat = restored.chat.map((item) => ({ ...item, status: item.status === 'pending' ? 'stopped' : item.status, restored: true }));
    return { snapshot: restored, issue: null };
  } catch {
    // Loading runs during React initialization and must stay read-only under StrictMode.
    return { snapshot: emptySnapshot(), issue: 'invalid' };
  }
}

export function saveConversationSession(value: ConversationSnapshot): boolean {
  let storage: Storage | undefined;
  try {
    storage = window.sessionStorage;
    const saved = snapshot(value);
    if (saved.chat.length === 0 && saved.draft === '' && saved.selectedDocumentIds.length === 0) {
      storage.removeItem(conversationSessionKey);
    } else {
      const raw = JSON.stringify({ schemaVersion: 1, ...saved });
      if (raw.length > maxSnapshotCharacters) throw new Error('Snapshot exceeds storage budget');
      storage.setItem(conversationSessionKey, raw);
    }
    return true;
  } catch {
    // Never leave an older conversation looking like the latest successfully saved state.
    discard(storage);
    return false;
  }
}
