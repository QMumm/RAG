import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { loadConversationSession, saveConversationSession, type ConversationSnapshot } from './conversationSession';

export function useConversationSession() {
  const [initial] = useState(loadConversationSession);
  const [chat, setChat] = useState(initial.snapshot.chat);
  const [draft, setDraft] = useState(initial.snapshot.draft);
  const [selectedDocumentIds, setSelectedDocumentIds] = useState(initial.snapshot.selectedDocumentIds);
  const [inspectedEntryId, setInspectedEntryId] = useState(initial.snapshot.inspectedEntryId);
  const [loadIssue, setLoadIssue] = useState(initial.issue);
  const [saveFailed, setSaveFailed] = useState(false);
  const snapshot = useMemo<ConversationSnapshot>(() => ({ chat, draft, selectedDocumentIds, inspectedEntryId }), [chat, draft, selectedDocumentIds, inspectedEntryId]);
  const latest = useRef(snapshot);

  useLayoutEffect(() => { latest.current = snapshot; }, [snapshot]);

  const save = useCallback(() => {
    const saved = saveConversationSession(latest.current);
    setSaveFailed(!saved);
    if (saved) setLoadIssue((issue) => issue === 'unavailable' ? null : issue);
    return saved;
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(save, 300);
    return () => window.clearTimeout(timer);
  }, [snapshot, save]);

  useEffect(() => {
    const flush = () => { saveConversationSession(latest.current); };
    window.addEventListener('pagehide', flush);
    return () => {
      window.removeEventListener('pagehide', flush);
      flush();
    };
  }, []);

  return {
    chat, setChat, draft, setDraft, selectedDocumentIds, setSelectedDocumentIds, inspectedEntryId, setInspectedEntryId,
    persistenceIssue: saveFailed || loadIssue === 'unavailable' ? 'unavailable' as const : loadIssue,
    dismissPersistenceIssue: () => { setLoadIssue(null); setSaveFailed(false); },
    retryPersistence: save,
  };
}
