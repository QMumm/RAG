import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from 'react';
import {
  ArrowDown, ArrowRight, ArrowUp, ArrowUpRight, BookOpen, ChevronDown, ChevronRight,
  CircleHelp, Download, File, FileText, FileUp, FlaskConical, Layers3, LoaderCircle, MessageCircle,
  PencilLine, Plus, RefreshCw, Search, Settings2, Sparkles, Square,
  Trash2, UploadCloud, X,
} from 'lucide-react';
import { api, ApiError, type ChunkPreview, type DocumentRecord, type Health, type RetrievalDebug, type StageCandidate } from './api';
import { ModelSettings } from './ModelSettings';
import { CitedAnswer } from './CitedAnswer';
import { FileMark } from './FileMark';
import { CopyButton } from './CopyButton';
import { downloadConversation } from './conversationExport';
import { useConversationSession } from './useConversationSession';
import type { ChatEntry } from './conversationSession';
import { selectConversationHistory } from './conversationHistory';
type MobilePanel = 'library' | 'chat' | 'inspect';
type Notice = { message: string; code?: string; requestId?: string; reparseDocuments?: boolean };

function errorNotice(error: unknown, fallback: string): Notice {
  return {
    message: error instanceof Error ? error.message : fallback,
    code: error instanceof ApiError ? error.code : undefined,
    requestId: error instanceof ApiError ? error.requestId : undefined,
  };
}

const stageMeta = [
  { id: 'bm25', name: '关键词召回', tag: 'BM25', color: 'violet', description: '按词项匹配和词频排序' },
  { id: 'vector', name: '语义召回', tag: 'VECTOR', color: 'blue', description: '按向量距离寻找语义相关片段' },
  { id: 'rrf', name: '排名融合', tag: 'RRF', color: 'amber', description: '融合不同召回器的候选名次' },
  { id: 'rerank', name: '精排相关性', tag: 'RERANK', color: 'green', description: '模型重新评估问题与片段的相关度' },
] as const;

const sampleQuestions = ['RAG 的两个阶段是什么？', 'BM25 和向量检索有什么区别？', '如何评估检索效果？'];
const questionTemplates = [
  { label: '解释概念', text: '请解释【填写概念】，并结合资料说明其适用条件与原文依据。' },
  { label: '比较概念', text: '请比较【填写概念一】和【填写概念二】，说明区别并引用原文依据。' },
  { label: '核对结论', text: '请核对“【填写结论】”是否得到资料支持，并说明适用条件和依据。' },
];
const questionPlaceholder = /【填写[^】]*】/;
const maxQuestionCharacters = 4000;
const chunkStrategyNames = { paragraph: '段落感知', fixed: '固定长度', markdown_heading: 'Markdown 标题' };

function formatSize(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '刚刚' : date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
}

function App() {
  const {
    chat, setChat, draft, setDraft, selectedDocumentIds, setSelectedDocumentIds, inspectedEntryId, setInspectedEntryId,
    persistenceIssue, dismissPersistenceIssue, retryPersistence,
  } = useConversationSession();
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [documentsLoaded, setDocumentsLoaded] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [serviceError, setServiceError] = useState<Notice | null>(null);
  const [rebuildRequired, setRebuildRequired] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [showLatestMessage, setShowLatestMessage] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [rebuilding, setRebuilding] = useState(false);
  const [reparsing, setReparsing] = useState(false);
  const [deletingDocument, setDeletingDocument] = useState<DocumentRecord | null>(null);
  const [modelSettingsOpen, setModelSettingsOpen] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [activePanel, setActivePanel] = useState<MobilePanel>('chat');
  const inspectOpen = activePanel === 'inspect';
  const [chunkLabOpen, setChunkLabOpen] = useState(false);
  const [expandedStages, setExpandedStages] = useState<string[]>(['rrf']);
  const [chunkStrategy, setChunkStrategy] = useState<ChunkPreview['strategy']>('paragraph');
  const [chunkMaxChars, setChunkMaxChars] = useState(800);
  const [chunkOverlap, setChunkOverlap] = useState(120);
  const chunkParamsValid = Number.isInteger(chunkMaxChars) && chunkMaxChars >= 80 && chunkMaxChars <= 4000 && Number.isInteger(chunkOverlap) && chunkOverlap >= 0 && chunkOverlap < chunkMaxChars;
  const [chunkPreview, setChunkPreview] = useState<ChunkPreview | null>(null);
  const [chunkPreviewing, setChunkPreviewing] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const chunkPreviewInput = useRef<HTMLInputElement>(null);
  const questionInput = useRef<HTMLTextAreaElement>(null);
  const chatContent = useRef<HTMLDivElement>(null);
  const followLatestMessage = useRef(true);
  const pendingDraftSelection = useRef<[number, number] | null>(null);
  const inspectorTrigger = useRef<HTMLButtonElement>(null);
  const inspectorFocusTarget = useRef<HTMLButtonElement | null>(null);
  const restoreInspectorFocus = useRef(false);
  const queryVersion = useRef(0);
  const queryInFlight = useRef(false);
  const activeQuery = useRef<{ entryId: string; controller: AbortController } | null>(null);
  const workspaceVersion = useRef(0);
  const uploadInFlight = useRef(false);
  const deleteInFlight = useRef(false);
  const rebuildInFlight = useRef(false);
  const chunkPreviewVersion = useRef(0);
  const chunkPreviewInFlight = useRef(false);
  const scopePending = selectedDocumentIds.length > 0 && !documentsLoaded;
  const scopeInvalid = documentsLoaded && selectedDocumentIds.some((id) => !documents.some((document) => document.document_id === id));
  const scopeBlocked = scopePending || scopeInvalid;
  const deleting = deletingDocument !== null;
  const workspaceBusy = isLoading || uploading || rebuilding || deleting;
  const draftNeedsEditing = questionPlaceholder.test(draft);
  const draftQuestionLength = Array.from(draft.trim()).length;
  const draftTooLong = draftQuestionLength > maxQuestionCharacters;
  const nextConversation = useMemo(() => selectConversationHistory(chat, selectedDocumentIds), [chat, selectedDocumentIds]);
  const operationInFlight = () => queryInFlight.current || uploadInFlight.current || rebuildInFlight.current || deleteInFlight.current;

  const refreshWorkspace = useCallback(async () => {
    const version = ++workspaceVersion.current;
    setRefreshing(true);
    const [healthResult, documentsResult] = await Promise.allSettled([api.health(), api.documents()]);
    if (version !== workspaceVersion.current) return;
    if (healthResult.status === 'fulfilled') {
      setHealth(healthResult.value);
      setRebuildRequired(healthResult.value.status === 'needs_rebuild');
    } else {
      setHealth(null);
    }
    if (documentsResult.status === 'fulfilled') {
      setDocuments(documentsResult.value);
      setDocumentsLoaded(true);
    }
    const failed = healthResult.status === 'rejected' ? healthResult : documentsResult.status === 'rejected' ? documentsResult : null;
    setServiceError(failed ? errorNotice(failed.reason, '服务暂时不可用') : null);
    setRefreshing(false);
  }, []);

  useEffect(() => { void refreshWorkspace(); }, [refreshWorkspace]);

  useEffect(() => () => {
    queryVersion.current += 1;
    activeQuery.current?.controller.abort();
  }, []);

  useLayoutEffect(() => {
    if (activePanel === 'chat' && followLatestMessage.current && chatContent.current) {
      chatContent.current.scrollTop = chatContent.current.scrollHeight;
    }
  }, [chat, activePanel, serviceError]);

  const returnToLatestMessage = () => {
    followLatestMessage.current = true;
    setShowLatestMessage(false);
    if (chatContent.current) chatContent.current.scrollTop = chatContent.current.scrollHeight;
  };

  const pauseFollowingForSource = useCallback(() => {
    followLatestMessage.current = false;
    setShowLatestMessage(true);
  }, []);

  useEffect(() => {
    if (pendingDraftSelection.current) {
      questionInput.current?.focus();
      questionInput.current?.setSelectionRange(...pendingDraftSelection.current);
      pendingDraftSelection.current = null;
    }
  }, [draft]);

  useEffect(() => {
    if (!inspectOpen && restoreInspectorFocus.current) {
      const target = inspectorFocusTarget.current;
      (target?.isConnected ? target : inspectorTrigger.current)?.focus({ preventScroll: true });
      restoreInspectorFocus.current = false;
    }
  }, [inspectOpen]);

  const showError = (error: unknown, fallback: string, reparseDocuments = false) => {
    const notice = { ...errorNotice(error, fallback), reparseDocuments };
    setServiceError(notice);
    if (notice.code === 'INDEX_REBUILD_REQUIRED') setRebuildRequired(true);
    if (notice.code === 'NETWORK_ERROR') setHealth(null);
  };

  const uploadFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (!files.length || operationInFlight()) return;
    uploadInFlight.current = true;
    setUploading(true);
    setIsDragging(false);
    let uploadedCount = 0;
    const failedUploads: Notice[] = [];
    try {
      for (const file of files) {
        try {
          await api.upload(file);
          uploadedCount += 1;
        } catch (error) {
          const notice = errorNotice(error, '上传失败');
          failedUploads.push({ ...notice, message: `${file.name}：${notice.message}` });
        }
      }
      if (uploadedCount > 0) {
        await refreshWorkspace();
        setActivePanel('chat');
      }
      if (failedUploads.length > 0) {
        const actionable = failedUploads.find((notice) => notice.code === 'INDEX_REBUILD_REQUIRED')
          ?? failedUploads.find((notice) => notice.code === 'NETWORK_ERROR') ?? failedUploads[0];
        setServiceError({
          ...actionable,
          message: failedUploads.length === 1 ? failedUploads[0].message
            : `${failedUploads.length} 个文件上传失败：${failedUploads.map((notice) => `${notice.message}${notice.requestId ? `（请求编号：${notice.requestId}）` : ''}`).join('；')}`,
          requestId: failedUploads.length === 1 ? actionable.requestId : undefined,
        });
        if (failedUploads.some((notice) => notice.code === 'INDEX_REBUILD_REQUIRED')) setRebuildRequired(true);
        if (failedUploads.some((notice) => notice.code === 'NETWORK_ERROR')) setHealth(null);
      }
    } finally {
      uploadInFlight.current = false;
      setUploading(false);
      if (fileInput.current) fileInput.current.value = '';
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (event.target.files) void uploadFiles(event.target.files);
  };

  const handleDrop = (event: DragEvent<HTMLElement>) => {
    event.preventDefault();
    setIsDragging(false);
    void uploadFiles(event.dataTransfer.files);
  };

  const generateAnswer = async (entry: ChatEntry) => {
    if (operationInFlight()) return;
    queryInFlight.current = true;
    const controller = new AbortController();
    activeQuery.current = { entryId: entry.id, controller };
    const version = ++queryVersion.current;
    setServiceError(null);
    setIsLoading(true);
    setIsDragging(false);
    setActivePanel('chat');
    setInspectedEntryId(entry.id);
    setExpandedStages(['rrf']);
    try {
      const result = entry.history?.length
        ? await api.query(entry.question, entry.documentIds, controller.signal, entry.history)
        : await api.query(entry.question, entry.documentIds, controller.signal);
      if (version !== queryVersion.current) return;
      setChat((items) => items.map((item) => item.id === entry.id
        ? { ...item, result, status: 'complete', restored: false } : item));
    } catch (error) {
      if (version === queryVersion.current) {
        setChat((items) => items.map((item) => item.id === entry.id
          ? { ...item, status: 'failed' } : item));
        showError(error, '暂时无法完成提问');
      }
    } finally {
      if (version === queryVersion.current) {
        activeQuery.current = null;
        queryInFlight.current = false;
        setIsLoading(false);
      }
    }
  };

  const handleAsk = async (event?: FormEvent<HTMLFormElement>, suggested?: string) => {
    event?.preventDefault();
    const nextQuestion = (suggested ?? draft).trim();
    if (!nextQuestion || Array.from(nextQuestion).length > maxQuestionCharacters || questionPlaceholder.test(nextQuestion) || operationInFlight() || scopeBlocked) return;
    const documentIds = selectedDocumentIds.length ? [...selectedDocumentIds] : undefined;
    const history = selectConversationHistory(chat, documentIds).history;
    const entry: ChatEntry = {
      id: crypto.randomUUID(), question: nextQuestion, result: null, status: 'pending',
      createdAt: new Date().toISOString(), documentIds,
      ...(history.length ? { history } : {}),
      scope: documentIds ? documentIds.map((id) => documents.find((document) => document.document_id === id)!.filename).join('、') : '全部资料',
    };
    followLatestMessage.current = true;
    setShowLatestMessage(false);
    setChat((items) => [...items, entry]);
    if (suggested === undefined) setDraft('');
    questionInput.current?.focus({ preventScroll: true });
    await generateAnswer(entry);
  };

  const stopAnswer = () => {
    const pending = activeQuery.current;
    if (!pending) return;
    queryVersion.current += 1;
    activeQuery.current = null;
    queryInFlight.current = false;
    pending.controller.abort();
    setIsLoading(false);
    setChat((items) => items.map((item) => item.id === pending.entryId
      ? { ...item, status: 'stopped' } : item));
    questionInput.current?.focus();
  };

  const editQuestion = (entry: ChatEntry) => {
    if (uploadInFlight.current || rebuildInFlight.current || deleteInFlight.current) return;
    stopAnswer();
    const prefix = draft && draft !== entry.question ? `${draft}\n\n` : '';
    const nextDraft = prefix + entry.question;
    pendingDraftSelection.current = [prefix.length, nextDraft.length];
    setDraft(nextDraft);
    setSelectedDocumentIds(entry.documentIds ? [...entry.documentIds] : []);
    setActivePanel('chat');
    questionInput.current?.focus();
    if (nextDraft === draft) {
      questionInput.current?.setSelectionRange(prefix.length, nextDraft.length);
      pendingDraftSelection.current = null;
    }
  };

  const retryAnswer = async (entry: ChatEntry) => {
    if (operationInFlight()) return;
    setChat((items) => items.map((item) => item.id === entry.id
      ? { ...item, result: null, status: 'pending' } : item));
    await generateAnswer(entry);
  };

  const insertQuestionTemplate = (template: string) => {
    if (operationInFlight() || scopeInvalid) return;
    const nextDraft = draft ? `${draft}\n\n${template}` : template;
    const placeholder = questionPlaceholder.exec(nextDraft);
    if (placeholder) pendingDraftSelection.current = [placeholder.index, placeholder.index + placeholder[0].length];
    setDraft(nextDraft);
    setActivePanel('chat');
  };

  const startNewConversation = () => {
    stopAnswer();
    queryVersion.current += 1;
    queryInFlight.current = false;
    setChat([]);
    setInspectedEntryId(null);
    inspectorFocusTarget.current = null;
    followLatestMessage.current = true;
    setShowLatestMessage(false);
    setDraft('');
    setIsLoading(false);
    setServiceError(null);
    setExpandedStages(['rrf']);
    questionInput.current?.focus();
  };

  const toggleDocumentScope = (documentId: string) => {
    if (operationInFlight()) return;
    setSelectedDocumentIds((current) => current.includes(documentId)
      ? current.filter((id) => id !== documentId)
      : current.length < 100 ? [...current, documentId] : current);
  };

  const useAllDocuments = () => {
    if (!operationInFlight()) setSelectedDocumentIds([]);
  };

  const deleteDocument = async (document: DocumentRecord) => {
    if (operationInFlight()) return;
    deleteInFlight.current = true;
    setDeletingDocument(document);
    setIsDragging(false);
    setServiceError(null);
    try {
      await api.remove(document.document_id);
      await refreshWorkspace();
    } catch (error) {
      showError(error, '删除失败');
    } finally {
      deleteInFlight.current = false;
      setDeletingDocument(null);
    }
  };

  const rebuildIndex = async (reparseDocuments = false) => {
    if (operationInFlight()) return;
    rebuildInFlight.current = true;
    setRebuilding(true);
    setReparsing(reparseDocuments);
    setIsDragging(false);
    setServiceError(null);
    try {
      await api.rebuild(reparseDocuments);
      setRebuildRequired(false);
      await refreshWorkspace();
    } catch (error) {
      if (!reparseDocuments) setRebuildRequired(true);
      showError(error, reparseDocuments ? '资料重新解析失败' : '索引重建失败', reparseDocuments);
      if (reparseDocuments) setActivePanel('chat');
    } finally {
      rebuildInFlight.current = false;
      setRebuilding(false);
      setReparsing(false);
    }
  };

  const previewChunks = async (file?: File) => {
    const selected = file ?? chunkPreviewInput.current?.files?.[0];
    if (!selected || !chunkParamsValid || chunkPreviewInFlight.current) return;
    const version = ++chunkPreviewVersion.current;
    chunkPreviewInFlight.current = true;
    setChunkPreview(null);
    setChunkPreviewing(true);
    try {
      const result = await api.chunkPreview(selected, chunkStrategy, chunkMaxChars, chunkOverlap);
      if (version === chunkPreviewVersion.current) setChunkPreview(result);
    } catch (error) {
      if (version === chunkPreviewVersion.current) showError(error, '切分预览失败');
    } finally {
      if (version === chunkPreviewVersion.current) {
        chunkPreviewInFlight.current = false;
        setChunkPreviewing(false);
        if (chunkPreviewInput.current) chunkPreviewInput.current.value = '';
      }
    }
  };

  const invalidateChunkPreview = () => {
    chunkPreviewVersion.current += 1;
    chunkPreviewInFlight.current = false;
    setChunkPreview(null);
    setChunkPreviewing(false);
  };

  const toggleStage = (stage: string) => {
    setExpandedStages((current) => current.includes(stage) ? current.filter((id) => id !== stage) : [...current, stage]);
  };

  const showPanel = (panel: MobilePanel) => {
    setActivePanel(panel);
  };

  const closeInspector = () => {
    restoreInspectorFocus.current = true;
    showPanel('chat');
  };

  const inspectAnswer = (entryId: string, trigger: HTMLButtonElement) => {
    inspectorFocusTarget.current = trigger;
    if (inspectOpen && inspectedEntryId === entryId) {
      closeInspector();
      return;
    }
    setInspectedEntryId(entryId);
    setExpandedStages(['rrf']);
    showPanel('inspect');
  };

  const exportConversation = () => {
    try {
      downloadConversation(chat);
    } catch {
      setServiceError({ message: '对话导出失败，请重试。' });
    }
  };

  const currentEntry = chat.find((entry) => entry.id === inspectedEntryId);
  const debug: RetrievalDebug | null = currentEntry?.result?.debug ?? null;
  const totalCandidates = debug ? new Set(Object.values(debug.stages).flat().map((candidate) => candidate.chunk_id)).size : 0;
  const timings = debug?.timings_ms ?? { bm25: 0, vector: 0, rrf: 0, rerank: 0, generation: 0, total: 0 };
  const candidateCounts = debug?.candidate_counts ?? { bm25: 0, vector: 0, rrf: 0, rerank: 0, final: 0 };
  const indexNeedsRebuild = rebuildRequired || health?.status === 'needs_rebuild';
  const canRefreshAfterError = serviceError && ['NETWORK_ERROR', 'SERVICE_NOT_READY', 'DOCUMENT_NOT_FOUND'].includes(serviceError.code ?? '');

  return (
    <div className={`app-shell${isDragging ? ' is-dragging' : ''}`} onDragOver={(event) => { event.preventDefault(); if (!operationInFlight()) setIsDragging(true); }} onDragLeave={(event) => { if (event.currentTarget === event.target) setIsDragging(false); }} onDrop={handleDrop}>
      {modelSettingsOpen && <ModelSettings onClose={() => setModelSettingsOpen(false)} onSaved={async (settings) => { setRebuildRequired(settings.index_requires_rebuild); await refreshWorkspace(); }} />}
      {isDragging && <div className="drop-overlay"><div className="drop-overlay-card"><UploadCloud size={32} /><strong>松开鼠标，加入学习资料</strong><span>支持 PDF、DOCX、TXT 和 Markdown</span></div></div>}

      <header className="topbar">
        <a className="brand" href="/" aria-label="RAG Studio 首页">
          <span className="brand-symbol"><Layers3 size={19} strokeWidth={2.4} /></span>
          <span className="brand-name">rag<span>studio</span></span>
          <span className="brand-edition">学习工作台</span>
        </a>
        <div className="topbar-center"><span className="workspace-dot" />本地工作区 <ChevronDown size={14} /></div>
        <div className="topbar-actions">
          <button type="button" className="model-settings-trigger" disabled={workspaceBusy} onClick={() => { if (!operationInFlight()) setModelSettingsOpen(true); }}><Settings2 size={15} /><span>模型设置</span></button>
          <span className={`service-pill${health ? ' is-online' : ' is-offline'}`}><span className="status-dot" />{health ? '服务已连接' : '等待连接'}</span>
        </div>
      </header>

      <div className="mobile-tabs" role="tablist" aria-label="工作区面板">
        <button role="tab" aria-controls="panel-library" aria-selected={activePanel === 'library'} className={activePanel === 'library' ? 'active' : ''} onClick={() => showPanel('library')}><BookOpen size={15} />资料</button>
        <button role="tab" aria-controls="panel-chat" aria-selected={activePanel === 'chat'} className={activePanel === 'chat' ? 'active' : ''} onClick={() => showPanel('chat')}><MessageCircle size={15} />问答</button>
        <button role="tab" aria-controls="panel-inspect" aria-selected={activePanel === 'inspect'} className={activePanel === 'inspect' ? 'active' : ''} onClick={() => showPanel('inspect')}><FlaskConical size={15} />检索链路</button>
      </div>

      <div className={`workspace-grid${inspectOpen ? ' inspect-open' : ''}`}>
        <aside id="panel-library" role="tabpanel" className={`library-panel panel-surface mobile-${activePanel}`} aria-label="知识库资料">
          <div className="panel-heading">
            <div><span className="eyebrow">YOUR LIBRARY</span><h1>知识库</h1></div>
          </div>
          <div className="library-summary">
            <span><strong>{health?.documents ?? documents.length}</strong> 份资料</span>
            <span className="summary-divider" />
            <span><strong>{health?.chunks ?? '—'}</strong> 个文本块</span>
          </div>

          <div className="section-row"><span className="section-label">资料文件</span><button className="text-action" disabled={workspaceBusy} onClick={() => fileInput.current?.click()}><Plus size={15} />添加</button></div>
          <div className="document-scope-summary"><span>{selectedDocumentIds.length ? `已选 ${selectedDocumentIds.length} 份资料` : '提问范围：全部资料'}</span>{selectedDocumentIds.length > 0 ? <button type="button" disabled={workspaceBusy} onClick={useAllDocuments}>使用全部资料</button> : <small>勾选文件可限定提问范围</small>}</div>
          <input ref={fileInput} className="visually-hidden" type="file" accept=".txt,.md,.pdf,.docx" multiple disabled={workspaceBusy} onChange={handleFileChange} aria-label="上传学习资料" />

          {uploading && <div className="uploading-row" role="status" aria-live="polite"><LoaderCircle size={15} className="spin" />正在解析并建立索引…</div>}
          {deletingDocument && <div className="uploading-row" role="status" aria-live="polite"><LoaderCircle size={15} className="spin" />正在删除 {deletingDocument.filename}…</div>}
          {documents.length === 0 && !uploading ? (
            <button className="upload-empty" disabled={workspaceBusy} onClick={() => fileInput.current?.click()}>
              <span className="upload-icon"><FileUp size={19} /></span>
              <strong>添加第一份资料</strong>
              <span>拖进文件，或点击这里选择</span>
              <small>PDF · DOCX · TXT · MD</small>
            </button>
          ) : (
            <div className="document-list" role="region" aria-label="资料文件列表" tabIndex={0}>
              {documents.map((document) => (
                <div className="document-row" key={document.document_id}>
                  <input className="document-scope-checkbox" type="checkbox" aria-label={`提问时使用 ${document.filename}`} checked={selectedDocumentIds.includes(document.document_id)} disabled={workspaceBusy || (selectedDocumentIds.length >= 100 && !selectedDocumentIds.includes(document.document_id))} onChange={() => toggleDocumentScope(document.document_id)} />
                  <FileMark filename={document.filename} />
                  <button className="document-main" onClick={() => { setActivePanel('chat'); questionInput.current?.focus(); }} title={`提问：${document.filename}`}>
                    <strong>{document.filename}</strong><span>{document.chunk_count} 个片段 · {formatSize(document.size_bytes)}</span>
                  </button>
                  <button className="icon-button delete-button" aria-label={`删除 ${document.filename}`} aria-busy={deletingDocument?.document_id === document.document_id} disabled={workspaceBusy} onClick={() => void deleteDocument(document)}>{deletingDocument?.document_id === document.document_id ? <LoaderCircle size={15} className="spin" /> : <Trash2 size={15} />}</button>
                </div>
              ))}
              <button className="add-another" disabled={workspaceBusy} onClick={() => fileInput.current?.click()}><Plus size={15} />添加更多资料</button>
            </div>
          )}

          <div className="library-bottom">
            <section className="chunk-lab" aria-label="切分实验">
              <button type="button" className="chunk-lab-toggle" aria-label="切分实验" aria-expanded={chunkLabOpen} aria-controls="chunk-lab-content" onClick={() => setChunkLabOpen((open) => !open)}><FlaskConical size={15} /><span>切分实验</span><small>学习工具</small><ChevronDown size={15} /></button>
              {chunkLabOpen && <div id="chunk-lab-content" className="chunk-lab-content">
              <p>比较不同策略如何把资料切成可检索片段。</p>
              <select aria-label="切分策略" disabled={chunkPreviewing} value={chunkStrategy} onChange={(event) => { setChunkStrategy(event.target.value as ChunkPreview['strategy']); invalidateChunkPreview(); }}>
                <option value="paragraph">段落感知</option>
                <option value="fixed">固定长度</option>
                <option value="markdown_heading">Markdown 标题</option>
              </select>
              <div className="chunk-parameters">
                <label>片段长度<input aria-label="片段长度" type="number" min={80} max={4000} step={1} disabled={chunkPreviewing} value={Number.isNaN(chunkMaxChars) ? '' : chunkMaxChars} onChange={(event) => { setChunkMaxChars(event.target.valueAsNumber); invalidateChunkPreview(); }} /></label>
                <label>重叠字符<input aria-label="重叠字符" type="number" min={0} max={Number.isFinite(chunkMaxChars) ? chunkMaxChars - 1 : 3999} step={1} disabled={chunkPreviewing} value={Number.isNaN(chunkOverlap) ? '' : chunkOverlap} onChange={(event) => { setChunkOverlap(event.target.valueAsNumber); invalidateChunkPreview(); }} /></label>
              </div>
              {!chunkParamsValid && <p role="status">长度须为 80–4000 的整数，重叠须为非负整数且小于长度。</p>}
              <input ref={chunkPreviewInput} className="visually-hidden" type="file" accept=".txt,.md,.pdf,.docx" disabled={chunkPreviewing} onChange={(event) => void previewChunks(event.target.files?.[0])} aria-label="选择切分实验文件" />
              <button className="chunk-preview-button" onClick={() => chunkPreviewInput.current?.click()} disabled={chunkPreviewing || !chunkParamsValid}>{chunkPreviewing ? <LoaderCircle size={14} className="spin" /> : <FlaskConical size={14} />}{chunkPreviewing ? '正在预览…' : '选择文件预览'}</button>
              {chunkPreview && <div className="chunk-preview-result"><div className="chunk-preview-summary"><strong>{chunkPreview.filename}</strong><span>{chunkPreview.chunk_count} 个片段</span></div><small aria-label="本次预览参数">{chunkStrategyNames[chunkPreview.strategy]} · 长度 {chunkPreview.max_chars} · 重叠 {chunkPreview.overlap}</small>{chunkPreview.chunks.slice(0, 3).map((chunk) => <article className="chunk-preview-card" key={chunk.index}><span>#{String(chunk.index + 1).padStart(2, '0')}</span><p>{chunk.text}</p></article>)}{chunkPreview.chunk_count > 3 && <small>仅展示前 3 个片段</small>}</div>}
              </div>}
            </section>
            <div className="index-card">
              <div className="index-card-heading"><span className={`index-icon${indexNeedsRebuild ? ' needs-rebuild' : ''}`}><Layers3 size={16} /></span><div><strong>{indexNeedsRebuild ? '索引需要更新' : '向量索引'}</strong><span>{health ? `${health.indexed_vectors} 条向量` : '等待 API 连接'}</span></div></div>
              {indexNeedsRebuild && <button className="rebuild-button" onClick={() => void rebuildIndex()} disabled={workspaceBusy}>{rebuilding ? <LoaderCircle size={14} className="spin" /> : <RefreshCw size={14} />}{rebuilding ? '正在重建…' : '重建索引'}</button>}
              {health?.embedding_model && <div className="model-note"><span className="model-led" />{health.embedding_model}</div>}
              {documents.length > 0 && <details className="document-maintenance"><summary>资料维护</summary><p>从原文件重新提取文字并建立索引，适用于更新解析方式后的已有资料。</p><button type="button" className="reparse-button" disabled={workspaceBusy} aria-busy={reparsing} onClick={() => void rebuildIndex(true)}>{reparsing ? <LoaderCircle size={14} className="spin" /> : <RefreshCw size={14} />}{reparsing ? '正在重新解析…' : '重新解析资料'}</button></details>}
            </div>
            <div className="privacy-note"><span className="privacy-lock">◈</span> 资料存储在当前工作区</div>
          </div>
        </aside>

        <main id="panel-chat" role="tabpanel" className={`chat-panel mobile-${activePanel}`} aria-label="RAG 问答">
          <div className="chat-toolbar">
            <div className="breadcrumbs"><span>工作区</span><ChevronRight size={14} /><strong>知识问答</strong></div>
            <div className="chat-toolbar-actions"><button ref={inspectorTrigger} type="button" className="inspect-trigger" aria-expanded={inspectOpen} aria-controls="panel-inspect" onClick={() => { inspectorFocusTarget.current = inspectorTrigger.current; if (inspectOpen) closeInspector(); else showPanel('inspect'); }}><FlaskConical size={15} /><span>检索链路</span></button><button type="button" className="icon-button" aria-label="导出对话" title="导出对话为 Markdown" disabled={chat.length === 0} onClick={exportConversation}><Download size={16} /></button><button className="icon-button" aria-label="刷新工作区" disabled={refreshing} onClick={() => void refreshWorkspace()}><RefreshCw size={16} className={refreshing ? 'spin' : ''} /></button><button className="icon-button" aria-label="新建对话" onClick={startNewConversation}><Plus size={17} /></button></div>
          </div>

          <div className="chat-content" ref={chatContent} onScroll={(event) => {
            const content = event.currentTarget;
            const nearBottom = content.scrollHeight - content.scrollTop - content.clientHeight <= 64;
            followLatestMessage.current = nearBottom;
            setShowLatestMessage(!nearBottom);
          }}>
            {persistenceIssue && <div className="notice-banner" role="alert"><CircleHelp size={17} /><span className="notice-copy">{persistenceIssue === 'invalid' ? '之前保存的本页会话无法读取，已开始新对话。' : '浏览器未能保存当前会话，刷新可能丢失内容。可导出对话保存。'}</span>{persistenceIssue === 'unavailable' && <button type="button" className="notice-recovery" onClick={retryPersistence}>重试保存</button>}<button type="button" aria-label="关闭会话保存提示" onClick={dismissPersistenceIssue}><X size={15} /></button></div>}
            {serviceError && <div className="notice-banner" role="alert"><CircleHelp size={17} /><span className="notice-copy">{serviceError.message}{serviceError.requestId && <small className="notice-request-id">请求编号：<code>{serviceError.requestId}</code></small>}</span>{(indexNeedsRebuild || serviceError.reparseDocuments) && <button className="notice-recovery" disabled={workspaceBusy} onClick={() => void rebuildIndex(serviceError.reparseDocuments === true)}>{rebuilding ? (reparsing ? '正在重新解析…' : '正在重建…') : serviceError.reparseDocuments ? '重试重新解析' : serviceError.code === 'INDEX_REBUILD_FAILED' ? '重试重建' : '重建索引'}</button>}{canRefreshAfterError && <button className="notice-recovery" disabled={refreshing} onClick={() => void refreshWorkspace()}>{refreshing ? '正在检查…' : serviceError.code === 'DOCUMENT_NOT_FOUND' ? '刷新资料' : '检查连接'}</button>}<button aria-label="关闭提示" onClick={() => setServiceError(null)}><X size={15} /></button></div>}

            {chat.length === 0 ? (
              <div className={`welcome-state${documents.length > 0 ? ' is-ready' : ''}`}>
                <div className="welcome-copy">
                  <div className="welcome-kicker"><span className="kicker-line" />RAG LEARNING WORKSPACE</div>
                  <h2>{documents.length > 0 ? <>资料已就绪，<br /><em>开始提问。</em></> : <>让每份资料，<br /><em>都能回答问题。</em></>}</h2>
                  <p className="welcome-description">{documents.length > 0 ? '直接提问，或勾选资料缩小范围。回答后展开来源，核对原文依据。' : '从文档切分到最终引用，沿着真实检索链路理解答案从哪里来。'}</p>
                  {documents.length === 0 && <button className="welcome-upload" disabled={workspaceBusy} onClick={() => fileInput.current?.click()}><FileUp size={16} />上传第一份资料<ArrowRight size={15} /></button>}
                  {documents.length === 0 && <div className="welcome-instructions"><span className="step-number">01</span><span>导入资料</span><ArrowRight size={14} /><span className="step-number">02</span><span>提问并检查来源</span></div>}
                </div>
                <div className="welcome-visual" aria-hidden="true">
                  <div className="visual-orbit visual-orbit-one" /><div className="visual-orbit visual-orbit-two" />
                  <div className="welcome-emblem"><div className="emblem-ring emblem-ring-one" /><div className="emblem-ring emblem-ring-two" /><div className="emblem-core"><Sparkles size={25} /></div><span className="emblem-dot dot-one" /><span className="emblem-dot dot-two" /><span className="emblem-dot dot-three" /></div>
                  <div className="visual-pipeline">
                    <div className="visual-pipeline-heading"><span><i />检索流程</span><small>RAG PIPELINE</small></div>
                    <div className="visual-pipeline-steps"><span>资料</span><i /><span>召回</span><i /><span>回答</span></div>
                    <div className="visual-pipeline-foot"><Layers3 size={13} />每一步都可检查</div>
                  </div>
                  <span className="visual-index">01 — 04</span>
                </div>
                <div className="welcome-suggestions">
                  <div className="suggestion-heading"><span>{documents.length ? '选择问题模板' : '开始探索'}</span><span>{documents.length ? '填入具体主题后发送' : '上传资料后提问效果更好'}</span></div>
                  <div className="suggestion-list">{documents.length > 0 ? questionTemplates.map((item, index) => <button key={item.label} className="suggestion-chip" disabled={workspaceBusy || scopeInvalid} onClick={() => insertQuestionTemplate(item.text)}><span className="suggestion-index">0{index + 1}</span><span>{item.label}</span><ArrowUpRight size={14} /></button>) : sampleQuestions.map((item, index) => <button key={item} className="suggestion-chip" disabled={workspaceBusy || scopeInvalid} onClick={() => void handleAsk(undefined, item)}><span className="suggestion-index">0{index + 1}</span><span>{item}</span><ArrowUpRight size={14} /></button>)}</div>
                </div>
              </div>
            ) : (
              <div className="conversation-stack">
                {chat.map((entry) => (
                  <article className="conversation-entry" key={entry.id}>
                    <div className="question-row"><span className="question-avatar">你</span><div><span className="message-meta">你的问题 <span>·</span> {formatTime(entry.createdAt)}</span><p>{entry.question}</p><div className="question-actions"><small className="question-scope">提问范围：{entry.scope}</small><button type="button" className="message-icon-button edit-question" aria-label="修改问题" title="修改问题" disabled={uploading || rebuilding || deleting} onClick={() => editQuestion(entry)}><PencilLine size={15} /></button></div></div></div>
                    <div className="answer-row"><span className="answer-avatar"><Sparkles size={16} /></span><div className="answer-body"><span className="message-meta"><strong>RAG 助手</strong><span>·</span>{entry.status === 'pending' ? '正在思考' : '基于你的资料'}</span>
                      {entry.status === 'pending' ? <div className="answer-pending"><div role="status" aria-live="polite"><span className="answer-progress">正在检索你的资料并生成回答…</span><div className="thinking-indicator" aria-hidden="true"><span /><span /><span /></div></div></div>
                        : entry.result ? <CitedAnswer text={entry.result.answer} sources={entry.result.sources} onNavigate={pauseFollowingForSource} />
                        : <div className="answer-recovery"><p>{entry.status === 'stopped' ? '已停止回答。' : '回答未完成，请重试。'}</p><button type="button" className="message-icon-button" aria-label="重新生成" title="重新生成" disabled={workspaceBusy} onClick={() => void retryAnswer(entry)}><RefreshCw size={15} /></button></div>}
                      {entry.result && <div className="answer-actions">
                        <CopyButton text={entry.result.answer} label="复制回答" />
                        {entry.result.debug && <button type="button" className="message-icon-button" aria-label="查看这条回答的检索链路" title="查看这条回答的检索链路" aria-expanded={inspectOpen && inspectedEntryId === entry.id} aria-controls="panel-inspect" onClick={(event) => inspectAnswer(entry.id, event.currentTarget)}><FlaskConical size={15} /></button>}
                      </div>}
                    </div></div>
                  </article>
                ))}
              </div>
            )}
          </div>

          <div className="composer-wrap">
            {chat.length > 0 && showLatestMessage && <div className="latest-message-wrap"><button type="button" className="latest-message-button" aria-label="回到最新消息" title="回到最新消息" onClick={returnToLatestMessage}><ArrowDown size={15} />最新消息</button></div>}
            {scopeInvalid && <p className="document-scope-error" role="alert">所选资料已不存在，请重新选择提问范围。</p>}
            {scopePending && <p className="document-scope-error" role="status">{serviceError ? '尚未获取资料列表，请刷新后再提问。' : '正在核对已选资料，请稍候。'}</p>}
            {documents.length === 0 && <div className="composer-hint"><span className="hint-star">✳</span>先添加资料，再开始针对知识库提问 <button disabled={workspaceBusy} onClick={() => fileInput.current?.click()}>上传资料 <ArrowRight size={13} /></button></div>}
            {draftNeedsEditing && <div className="composer-hint" id="question-template-hint" role="status">请先填写问题中的占位内容。</div>}
            {draftTooLong && <div className="composer-hint" id="question-length-hint" role="status">问题最多 {maxQuestionCharacters} 个字符，当前 {draftQuestionLength} 个。请缩短后再发送。</div>}
            {!scopeBlocked && (nextConversation.history.length > 0 ? <div className="composer-hint" role="status">将结合前 {nextConversation.history.length} 轮问答理解问题</div> : nextConversation.unavailable ? <div className="composer-hint" role="status">上一轮没有可用资料，请在问题中写明主题。</div> : nextConversation.limited ? <div className="composer-hint" role="status">前文较长，请在问题中写明主题。</div> : null)}
            <form className="composer" onSubmit={(event) => void handleAsk(event)}>
              <textarea ref={questionInput} aria-label="输入问题" aria-describedby={[draftNeedsEditing && 'question-template-hint', draftTooLong && 'question-length-hint'].filter(Boolean).join(' ') || undefined} aria-invalid={draftTooLong || undefined} placeholder="问问你资料里的内容…" value={draft} rows={2} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.nativeEvent.keyCode !== 229) { event.preventDefault(); void handleAsk(); } }} />
              <div className="composer-footer"><div className="composer-context"><span className="context-dot" />{selectedDocumentIds.length ? `已选 ${selectedDocumentIds.length} 份资料` : documents.length > 0 ? `${documents.length} 份资料已就绪` : '等待添加学习资料'}<span className="composer-shortcut">↵ 发送 · ⇧↵ 换行</span></div>{isLoading ? <button className="send-button is-stopping" type="button" aria-label="停止回答" title="停止回答" onClick={(event) => { event.preventDefault(); stopAnswer(); }}><Square size={14} fill="currentColor" strokeWidth={0} /></button> : <button className="send-button" type="submit" aria-label="发送问题" title="发送问题" disabled={!draft.trim() || draftNeedsEditing || draftTooLong || workspaceBusy || scopeBlocked}><ArrowUp size={19} strokeWidth={2.3} /></button>}</div>
            </form>
            <div className="composer-disclaimer">回答由 AI 生成 · 请结合来源片段核实信息 <span>本地学习模式</span></div>
          </div>
        </main>

        {inspectOpen && <aside id="panel-inspect" role="tabpanel" className={`inspect-panel panel-surface mobile-${activePanel}`} aria-label="RAG 检索流程检查">
          <div className="inspect-heading"><div><span className="eyebrow">UNDER THE HOOD</span><h2>检索链路</h2></div><button type="button" className="icon-button" aria-label="关闭检索链路" onClick={closeInspector}><X size={16} /></button></div>
          {currentEntry && <p className="inspect-question" aria-label="当前检查的问题" title={currentEntry.question}>{currentEntry.question}</p>}
          {debug?.query_context && <details className="query-context"><summary>本次检索问题</summary><p>{debug.query_context.retrieval_question}</p><small>结合前 {debug.query_context.history_turns} 轮问答</small></details>}
          <div className="pipeline-caption"><span className="pipeline-live"><span />{currentEntry ? '本次查询' : 'RAG PIPELINE'}</span><span className="pipeline-count">{currentEntry ? `${totalCandidates} 个候选` : '4 步检索'}</span></div>

          {!currentEntry ? (
            <div className="inspect-empty"><div className="pipeline-orbit"><span className="orbit-center"><Search size={19} /></span><span className="orbit-node orbit-node-one"><FileText size={12} /></span><span className="orbit-node orbit-node-two"><Layers3 size={12} /></span><span className="orbit-node orbit-node-three"><Sparkles size={12} /></span></div><strong>每个答案，都有迹可循</strong><p>提出一个问题，看看关键词与语义如何召回候选片段，再由 RRF 汇合、重排筛选。</p><div className="inspect-legend"><span><i className="legend-dot legend-violet" />召回</span><span><i className="legend-dot legend-amber" />融合</span><span><i className="legend-dot legend-green" />精排</span></div></div>
          ) : currentEntry.status === 'pending' ? (
            <div className="debug-unavailable"><LoaderCircle size={20} className="spin" /><strong>正在检索并生成回答</strong><p>完成后可查看本次查询的候选与耗时。</p></div>
          ) : !debug ? (
            <div className="debug-unavailable"><CircleHelp size={20} /><strong>{currentEntry.restored ? '这条回答已从本页会话恢复' : '当前回答没有检索调试数据'}</strong><p>{currentEntry.restored ? '回答正文和引用已保留。再次提问可查看新的检索链路。' : '请确认 API 已启用阶段候选调试响应。'}</p></div>
          ) : (
            <div className="stage-list">{stageMeta.map((stage, index) => {
              const candidates = debug.stages[stage.id as keyof RetrievalDebug['stages']] ?? [];
              const skipped = stage.id === 'rerank' && !debug.rerank_enabled;
              const isOpen = expandedStages.includes(stage.id);
              return <section className={`stage-card stage-${stage.color}${skipped ? ' stage-skipped' : ''}${isOpen ? ' stage-open' : ''}`} key={stage.id}>
                <button className="stage-toggle" onClick={() => toggleStage(stage.id)} aria-expanded={isOpen} aria-label={`${stage.name} ${stage.tag}`}>
                  <span className="stage-index">0{index + 1}</span><span className="stage-rail"><i /></span><span className="stage-main"><span className="stage-title-line"><strong>{stage.name}</strong><span className="stage-tag">{stage.tag}</span></span><small>{skipped ? '当前未启用，沿用 RRF 排序' : stage.description}</small></span><span className="stage-count">{skipped ? '跳过' : candidates.length}<ChevronDown size={15} /></span>
                </button>
                {isOpen && <div className="candidate-list">{skipped ? <div className="stage-empty"><span className="skipped-mark"><ArrowDown size={15} /></span><span>没有配置重排模型。<br />最终引用沿用 RRF 的结果。</span></div> : candidates.length === 0 ? <div className="stage-empty"><span className="empty-rank">—</span><span>这一步没有召回候选。</span></div> : candidates.slice(0, 8).map((candidate) => <CandidateCard candidate={candidate} key={`${stage.id}:${candidate.chunk_id}`} />)}</div>}
              </section>;
            })}</div>
          )}

          {debug && <div className="pipeline-metrics" aria-label="检索耗时与候选统计"><div className="metrics-heading"><span>本次查询统计</span><strong>{timings.total.toFixed(1)} ms</strong></div><div className="metrics-grid"><span>BM25 <b>{timings.bm25.toFixed(1)} ms</b></span><span>向量 <b>{timings.vector.toFixed(1)} ms</b></span><span>RRF <b>{timings.rrf.toFixed(1)} ms</b></span><span>重排 <b>{debug.rerank_enabled ? `${timings.rerank.toFixed(1)} ms` : '未启用'}</b></span><span>生成 <b>{timings.generation.toFixed(1)} ms</b></span></div><small>候选：BM25 {candidateCounts.bm25} / 向量 {candidateCounts.vector} / RRF {candidateCounts.rrf} / 重排 {candidateCounts.rerank}，最终引用 {candidateCounts.final}</small></div>}

          <div className="inspect-footer"><div className="inspector-note-icon"><FlaskConical size={15} /></div><p><strong>检查检索过程</strong><br />对照候选与来源，判断问题出在召回、排序还是回答。</p></div>
        </aside>}
      </div>
      <footer className="app-footer"><span>RAG STUDIO <i /> LEARNING EDITION</span><span><span className={`footer-status${health ? '' : ' offline'}`} />{health ? '本地知识库已同步' : '等待本地服务'} <span className="footer-separator">·</span> v0.1.0</span></footer>
    </div>
  );
}

function CandidateCard({ candidate }: { candidate: StageCandidate }) {
  const [expanded, setExpanded] = useState(false);
  const score = candidate.score == null ? '—' : candidate.score.toFixed(3);
  const preview = candidate.text.length > 112 ? `${candidate.text.slice(0, 112).trimEnd()}…` : candidate.text;
  return (
    <div className={`candidate-card${expanded ? ' candidate-expanded' : ''}`}>
      <button className="candidate-toggle" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded}>
        <span className="candidate-rank">{String(candidate.rank).padStart(2, '0')}</span><span className="candidate-copy"><span className="candidate-source"><File size={12} />{candidate.filename}{candidate.page_number ? ` · p.${candidate.page_number}` : ''}</span><span className="candidate-preview">{expanded ? candidate.text : preview}</span></span><span className="candidate-score"><small>{candidate.score_label ?? 'SCORE'}</small><strong>{score}</strong></span>
      </button>
    </div>
  );
}

export default App;
