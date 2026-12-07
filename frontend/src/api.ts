import type { ConversationTurn } from './conversationHistory';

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
};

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

async function request<T>(path: string, init?: RequestInit): Promise<T> {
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
  if (response.status === 204) return undefined as T;
  try {
    return await response.json() as T;
  } catch (error) {
    if (init?.signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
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
  upload: async (file: File) => {
    const body = new FormData();
    body.append('file', file);
    return request<DocumentRecord>('/api/v1/documents', { method: 'POST', body });
  },
  remove: (documentId: string) =>
    request<void>(`/api/v1/documents/${encodeURIComponent(documentId)}`, { method: 'DELETE' }),
  query: (question: string, documentIds?: string[], signal?: AbortSignal, history?: ConversationTurn[]) =>
    request<QueryResult>('/api/v1/query', {
      method: 'POST',
      signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: 5, include_debug: true, ...(documentIds !== undefined ? { document_ids: documentIds } : {}), ...(history?.length ? { history } : {}) }),
    }),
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
