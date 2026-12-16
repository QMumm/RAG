import type { ConversationTurn } from './conversationHistory';
import { parseDocumentChunks } from './documentChunksResponse';
import { parseQueryEvidence, parseQueryResult } from './queryResponse';

export type DocumentRecord = {
  document_id: string;
  filename: string;
  size_bytes: number;
  chunk_count: number;
  created_at: string;
};

export type Health = {
  status: string;
  documents: number;
  chunks: number;
  indexed_vectors: number;
  embedding_model: string;
  generation_model?: string;
  rerank_model?: string;
};

export type StoredChunk = {
  chunk_id: string;
  index: number;
  text: string;
  page_number: number | null;
  char_count: number;
};

export type DocumentChunksResponse = {
  document_id: string;
  filename: string;
  size_bytes: number;
  chunk_count: number;
  total_chars: number;
  created_at: string;
  chunks: StoredChunk[];
};

export type DocumentChunkPage = DocumentChunksResponse & {
  page: number;
  page_size: number;
  matched_count: number;
  min_chars: number | null;
  max_chars: number | null;
  max_page: number | null;
};

export const chunksPerPage = 50;

export type ModelTarget = 'generation' | 'embedding' | 'rerank';
export type ModelEndpoint = {
  provider: 'ollama' | 'openai' | 'openai_responses' | 'anthropic' | 'gemini' | 'fastembed' | 'none' | 'cohere' | 'cross_encoder';
  base_url: string;
  model: string;
  api_key_configured: boolean;
};
export type ModelConfiguration = Record<ModelTarget, ModelEndpoint> & { index_requires_rebuild: boolean };
export type ModelEndpointInput = Omit<ModelEndpoint, 'api_key_configured'> & {
  api_key?: string | null;
  clear_api_key?: boolean;
};
export type ModelConfigurationInput = Record<ModelTarget, ModelEndpointInput>;
export type ModelConnectionResult = { status: 'ok'; target: ModelTarget; duration_ms: number };
export type ModelCatalogTarget = Exclude<ModelTarget, 'rerank'>;
export type ModelCatalog = { target: ModelCatalogTarget; models: { id: string }[]; truncated: boolean };

export type StageCandidate = {
  rank: number;
  chunk_id: string;
  filename: string;
  page_number: number | null;
  text: string;
  score: number | null;
  score_label?: string;
  bm25_rank?: number | null;
  vector_rank?: number | null;
  rrf_rank?: number | null;
};

export type RetrievalDebug = {
  query_context?: { retrieval_question: string; history_turns: number };
  stages: {
    bm25: StageCandidate[];
    vector: StageCandidate[];
    rrf: StageCandidate[];
    rerank: StageCandidate[];
  };
  rerank_enabled: boolean;
  timings_ms: {
    query_rewrite?: number;
    bm25: number;
    vector: number;
    rrf: number;
    rerank: number;
    generation: number;
    total: number;
  };
  candidate_counts: {
    bm25: number;
    vector: number;
    rrf: number;
    rerank: number;
    final: number;
  };
};

export type ChunkPreview = {
  filename: string;
  strategy: 'paragraph' | 'fixed' | 'markdown_heading';
  max_chars: number;
  overlap: number;
  chunk_count: number;
  chunks: { index: number; text: string; page_number: number | null }[];
};

export type Citation = {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  page_end?: number | null;
  text: string;
  score: number | null;
};

export type QueryResult = {
  answer: string;
  sources: Citation[];
  debug?: RetrievalDebug | null;
};

export type QueryStreamStage = 'rewriting' | 'retrieving' | 'generating';
export type QueryStreamHandlers = {
  onStage?: (stage: QueryStreamStage) => void;
  onEvidence?: (sources: Citation[], debug: RetrievalDebug | null) => void;
  onDelta?: (delta: string) => void;
};

const queryStreamHandlers = new WeakMap<AbortSignal, QueryStreamHandlers>();

export function registerQueryStream(signal: AbortSignal, handlers: QueryStreamHandlers): void {
  queryStreamHandlers.set(signal, handlers);
}

const apiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

const errorMessages: Record<string, string> = {
  INDEX_REBUILD_REQUIRED: '资料索引需要更新。请重建索引，完成后重新提问或上传。',
  FILE_TOO_LARGE: '文件超过上传大小限制。请缩小文件后重新选择上传。',
  INVALID_DOCUMENT: '无法解析这份资料。请确认文件格式受支持，且包含可提取的文字后重新上传。',
  PROVIDER_UNAVAILABLE: '模型服务暂时不可用。请检查 Ollama 或云端模型配置，恢复后重试。',
  INDEX_REBUILD_FAILED: '索引重建未完成，原索引已保留。请检查磁盘空间和目录权限后重试重建。',
  SERVICE_NOT_READY: 'RAG 服务尚未就绪。请等待后端启动后检查连接。',
  VALIDATION_ERROR: '请求内容不符合要求。请检查问题、文件或切分参数后重试。',
  DOCUMENT_NOT_FOUND: '这份资料已不存在。请刷新工作区后重试。',
  INTERNAL_ERROR: '服务处理失败。请稍后重试；如持续失败，请保留请求编号以便排查。',
  MODEL_SETTINGS_INVALID: '模型配置无效。请检查模型名、服务地址和密钥；地址应包含 http:// 或 https://，不要在地址中填写密钥。',
  MODEL_SETTINGS_SAVE_FAILED: '模型配置未保存。请检查本机数据目录的写入权限后重试。',
};

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly requestId?: string;

  constructor(message: string, code = 'HTTP_ERROR', status = 0, requestId?: string) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
    this.requestId = requestId;
  }
}

function validateQueryPayload<T>(payload: unknown, parse: (value: unknown) => T, response: Response): T {
  try {
    return parse(payload);
  } catch {
    throw new ApiError(
      '服务返回的数据无法读取。请稍后重试。', 'HTTP_ERROR', response.status,
      response.headers.get('X-Request-ID') ?? undefined,
    );
  }
}

function legacyDetail(detail: unknown, fallback: string): string {
  if (typeof detail === 'string' && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const messages = detail.flatMap((item) => (
      item && typeof item === 'object' && typeof item.msg === 'string' ? [item.msg] : []
    ));
    if (messages.length) return `请求参数有误：${messages.join('；')}`;
  }
  return fallback;
}

async function request<T>(path: string, init?: RequestInit, parse?: (value: unknown) => T): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${apiBase}${path}`, init);
  } catch (error) {
    if (init?.signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
    throw new ApiError('连接不到 RAG 服务。请确认后端已启动，并检查服务地址后重试。', 'NETWORK_ERROR');
  }
  if (!response.ok) {
    let detail = `请求失败（${response.status}）`;
    let code = response.status === 409 ? 'INDEX_REBUILD_REQUIRED' : 'HTTP_ERROR';
    let requestId = response.headers.get('X-Request-ID') ?? undefined;
    try {
      const body: unknown = await response.json();
      if (body && typeof body === 'object') {
        const envelope = body as Record<string, unknown>;
        detail = legacyDetail(envelope.detail, detail);
        if (typeof envelope.code === 'string' && envelope.code) code = envelope.code;
        if (typeof envelope.request_id === 'string' && envelope.request_id) requestId = envelope.request_id;
      }
    } catch (error) {
      if (init?.signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
      // Keep the HTTP status when the server returned a non-JSON response.
    }
    const isConnectionDiagnostic = (path === '/api/v1/model-settings/test' || path === '/api/v1/model-settings/models') && code === 'PROVIDER_UNAVAILABLE';
    const message = isConnectionDiagnostic ? detail : typeof errorMessages[code] === 'string' ? errorMessages[code] : detail;
    throw new ApiError(message, code, response.status, requestId);
  }
  if (response.status === 204 && !parse) return undefined as T;
  try {
    const payload: unknown = await response.json();
    init?.signal?.throwIfAborted();
    return parse ? parse(payload) : payload as T;
  } catch (error) {
    if (init?.signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
    throw new ApiError('服务返回的数据无法读取。请稍后重试。', 'HTTP_ERROR', response.status, response.headers.get('X-Request-ID') ?? undefined);
  }
}

async function parseSseQuery(
  response: Response,
  signal?: AbortSignal,
): Promise<QueryResult> {
  const handlers = signal ? queryStreamHandlers.get(signal) : undefined;
  const headerRequestId = response.headers.get('X-Request-ID') ?? undefined;
  const reader = response.body?.getReader();
  if (!reader) {
    throw new ApiError('服务返回的数据无法读取。请稍后重试。', 'HTTP_ERROR', response.status, headerRequestId);
  }
  const decoder = new TextDecoder();
  let buffer = '';
  let dataLines: string[] = [];
  let finalResult: QueryResult | null = null;

  const handlePayload = (rawData: string) => {
    signal?.throwIfAborted();
    const trimmed = rawData.trim();
    if (!trimmed) return;
    let payload: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Invalid event');
      payload = parsed as Record<string, unknown>;
    } catch {
      throw new ApiError('服务返回的数据无法读取。请稍后重试。', 'HTTP_ERROR', response.status, headerRequestId);
    }
    const type = payload.type;
    if (type === 'stage' && (payload.stage === 'rewriting' || payload.stage === 'retrieving' || payload.stage === 'generating')) {
      handlers?.onStage?.(payload.stage);
    } else if (type === 'evidence') {
      const evidence = validateQueryPayload(payload, parseQueryEvidence, response);
      handlers?.onEvidence?.(evidence.sources, evidence.debug);
    } else if (type === 'delta' && typeof payload.text === 'string') {
      handlers?.onDelta?.(payload.text);
    } else if (type === 'done') {
      finalResult = validateQueryPayload(payload, parseQueryResult, response);
    } else if (type === 'error') {
      const code = typeof payload.code === 'string' && payload.code ? payload.code : 'HTTP_ERROR';
      const detail = typeof payload.detail === 'string' && payload.detail ? payload.detail : '请求失败';
      const status = typeof payload.status === 'number' ? payload.status : 500;
      const reqId = typeof payload.request_id === 'string' ? payload.request_id : headerRequestId;
      const message = typeof errorMessages[code] === 'string' ? errorMessages[code] : detail;
      throw new ApiError(message, code, status, reqId);
    }
  };

  const consumeLines = (atEnd = false) => {
    while (true) {
      const end = buffer.search(/[\r\n]/);
      if (end < 0) return;
      // A CRLF separator may be split between network chunks.
      if (buffer[end] === '\r' && end === buffer.length - 1 && !atEnd) return;
      const line = buffer.slice(0, end);
      const separatorLength = buffer[end] === '\r' && buffer[end + 1] === '\n' ? 2 : 1;
      buffer = buffer.slice(end + separatorLength);
      if (line === '') {
        const data = dataLines.join('\n');
        dataLines = [];
        handlePayload(data);
        if (finalResult) return;
      } else if (line.startsWith('data:')) {
        const value = line.slice(5);
        dataLines.push(value.startsWith(' ') ? value.slice(1) : value);
      }
    }
  };

  try {
    while (true) {
      signal?.throwIfAborted();
      const { value, done } = await reader.read();
      signal?.throwIfAborted();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      consumeLines();
      signal?.throwIfAborted();
      if (finalResult) return finalResult;
    }
    buffer += decoder.decode();
    // SSE events are committed only by a blank line; discard an unfinished frame.
    consumeLines(true);
  } catch (error) {
    if (signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
    if (error instanceof ApiError) throw error;
    throw new ApiError('连接中断，未能接收完整回答。请重试。', 'NETWORK_ERROR', 0, headerRequestId);
  } finally {
    try { await reader.cancel(); } catch { /* Stream already closed. */ }
  }

  if (!finalResult) {
    throw new ApiError('服务返回的数据不完整。请重试。', 'HTTP_ERROR', response.status, headerRequestId);
  }
  return finalResult;
}

async function queryRequest(
  question: string,
  documentIds?: string[],
  signal?: AbortSignal,
  history?: ConversationTurn[],
  topK = 5,
): Promise<QueryResult> {
  const init: RequestInit = {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream, application/json',
    },
    body: JSON.stringify({
      question,
      top_k: topK,
      include_debug: true,
      ...(documentIds !== undefined ? { document_ids: documentIds } : {}),
      ...(history?.length ? { history } : {}),
    }),
  };
  let response: Response;
  try {
    response = await fetch(`${apiBase}/api/v1/query`, init);
  } catch (error) {
    if (signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
    throw new ApiError('连接不到 RAG 服务。请确认后端已启动，并检查服务地址后重试。', 'NETWORK_ERROR');
  }
  if (!response.ok) {
    let detail = `请求失败（${response.status}）`;
    let code = response.status === 409 ? 'INDEX_REBUILD_REQUIRED' : 'HTTP_ERROR';
    let requestId = response.headers.get('X-Request-ID') ?? undefined;
    try {
      const body: unknown = await response.json();
      if (body && typeof body === 'object') {
        const envelope = body as Record<string, unknown>;
        detail = legacyDetail(envelope.detail, detail);
        if (typeof envelope.code === 'string' && envelope.code) code = envelope.code;
        if (typeof envelope.request_id === 'string' && envelope.request_id) requestId = envelope.request_id;
      }
    } catch (error) {
      if (signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
    }
    const message = typeof errorMessages[code] === 'string' ? errorMessages[code] : detail;
    throw new ApiError(message, code, response.status, requestId);
  }
  const contentType = response.headers.get('content-type')?.toLowerCase() ?? '';
  if (contentType.includes('text/event-stream') && response.body) {
    return parseSseQuery(response, signal);
  }
  try {
    const payload: unknown = await response.json();
    signal?.throwIfAborted();
    return validateQueryPayload(payload, parseQueryResult, response);
  } catch (error) {
    if (signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
    throw new ApiError('服务返回的数据无法读取。请稍后重试。', 'HTTP_ERROR', response.status, response.headers.get('X-Request-ID') ?? undefined);
  }
}

export const api = {
  modelSettings: () => request<ModelConfiguration>('/api/v1/model-settings'),
  saveModelSettings: (settings: ModelConfigurationInput) =>
    request<ModelConfiguration>('/api/v1/model-settings', {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settings),
    }),
  testModelConnection: (settings: ModelConfigurationInput, target: ModelTarget) =>
    request<ModelConnectionResult>('/api/v1/model-settings/test', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...settings, target }),
    }),
  listModels: (connection: ModelEndpointInput, target: ModelCatalogTarget) =>
    request<ModelCatalog>('/api/v1/model-settings/models', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ connection, target }),
    }),
  health: () => request<Health>('/health'),
  documents: () => request<DocumentRecord[]>('/api/v1/documents'),
  documentChunks: (documentId: string, signal?: AbortSignal, page = 1, query = '') => {
    const params = new URLSearchParams({ page: String(page), page_size: String(chunksPerPage) });
    if (query) params.set('q', query);
    return request<DocumentChunksResponse | DocumentChunkPage>(
      `/api/v1/documents/${encodeURIComponent(documentId)}/chunks?${params}`, { signal },
      (value) => parseDocumentChunks(value, documentId, page, chunksPerPage, Boolean(query)),
    );
  },
  upload: async (file: File) => {
    const body = new FormData();
    body.append('file', file);
    return request<DocumentRecord>('/api/v1/documents', { method: 'POST', body });
  },
  remove: (documentId: string) =>
    request<void>(`/api/v1/documents/${encodeURIComponent(documentId)}`, { method: 'DELETE' }),
  query: (question: string, documentIds?: string[], signal?: AbortSignal, history?: ConversationTurn[], topK = 5) =>
    queryRequest(question, documentIds, signal, history, topK),
  rebuild: (reparseDocuments = false) =>
    request<{ status: string; chunks_reembedded: number }>(`/api/v1/index/rebuild${reparseDocuments ? '?reparse_documents=true' : ''}`, { method: 'POST' }),
  chunkPreview: async (file: File, strategy: ChunkPreview['strategy'], maxChars: number, overlap: number) => {
    const body = new FormData();
    body.append('file', file);
    return request<ChunkPreview>(
      `/api/v1/chunk-preview?strategy=${encodeURIComponent(strategy)}&max_chars=${maxChars}&overlap=${overlap}`,
      { method: 'POST', body },
    );
  },
};
