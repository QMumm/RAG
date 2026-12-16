import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Check, Eye, EyeOff, LoaderCircle, Settings2, X } from 'lucide-react';
import { api, ApiError, type ModelCatalog, type ModelCatalogTarget, type ModelConfiguration, type ModelConfigurationInput, type ModelEndpointInput, type ModelTarget } from './api';

const targets: { id: ModelTarget; title: string; description: string }[] = [
  { id: 'generation', title: '回答生成', description: '根据检索资料生成回答，可使用本地模型或云端 API。' },
  { id: 'embedding', title: '向量模型', description: '用于资料索引和语义检索。更换服务或模型后需要重建索引。' },
  { id: 'rerank', title: '候选重排', description: '可选：对召回片段再次排序，不影响已保存的向量索引。' },
];

const generationProtocols = [
  { id: 'ollama', label: 'Ollama（本机 / 自建）', baseUrl: 'http://127.0.0.1:11434', model: 'qwen2.5:3b', help: '填写服务根地址，例如 http://127.0.0.1:11434，不需要 /api 后缀。' },
  { id: 'openai', label: 'OpenAI 兼容 API（自建 / 云端）', baseUrl: 'https://api.openai.com/v1', model: 'gpt-4o-mini', help: '填写 API 根地址，例如 http://127.0.0.1:1234/v1；应用追加 /chat/completions。' },
  { id: 'openai_responses', label: 'OpenAI Responses API', baseUrl: 'https://api.openai.com/v1', model: 'gpt-4o-mini', help: '填写支持 Responses 的 API 根地址，例如 https://api.openai.com/v1；应用追加 /responses。' },
  { id: 'anthropic', label: 'Anthropic Messages API', baseUrl: 'https://api.anthropic.com/v1', model: 'claude-sonnet-4-5', help: '填写 Messages API 根地址，例如 https://api.anthropic.com/v1；应用追加 /messages。' },
  { id: 'gemini', label: 'Gemini 原生 API', baseUrl: 'https://generativelanguage.googleapis.com/v1beta', model: 'gemini-2.5-flash', help: '填写 Gemini API 根地址，例如 https://generativelanguage.googleapis.com/v1beta；应用使用 models/{模型名}:generateContent。' },
] as const;

const protocolDefaults: Record<ModelTarget, readonly { id: ModelEndpointInput['provider']; baseUrl: string; model: string }[]> = {
  generation: generationProtocols,
  embedding: [
    { id: 'ollama', baseUrl: 'http://127.0.0.1:11434', model: 'bge-m3' },
    { id: 'openai', baseUrl: 'https://api.openai.com/v1', model: 'text-embedding-3-small' },
    { id: 'fastembed', baseUrl: '', model: 'BAAI/bge-small-zh-v1.5' },
  ],
  rerank: [
    // Disabled reranking can still expose the backend's default address and model.
    { id: 'none', baseUrl: 'https://api.cohere.com/v2', model: 'BAAI/bge-reranker-base' },
    { id: 'cross_encoder', baseUrl: '', model: 'BAAI/bge-reranker-base' },
    { id: 'cohere', baseUrl: 'https://api.cohere.com/v2', model: 'rerank-v3.5' },
  ],
};

function protocolChange(target: ModelTarget, draft: ModelEndpointInput, provider: ModelEndpointInput['provider']): Partial<ModelEndpointInput> {
  const previous = protocolDefaults[target].find((protocol) => protocol.id === draft.provider);
  const next = protocolDefaults[target].find((protocol) => protocol.id === provider);
  if (!next) return { provider, api_key: '', clear_api_key: false };
  const nextIsLocal = provider === 'fastembed' || provider === 'cross_encoder' || provider === 'none';
  const previousIsLocal = draft.provider === 'fastembed' || draft.provider === 'cross_encoder';
  const normalized = draft.base_url.trim().replace(/\/+$/, '');
  const wasDefaultUrl = !normalized || normalized === previous?.baseUrl
    || (draft.provider === 'ollama' && normalized === 'http://localhost:11434');
  return {
    provider, api_key: '', clear_api_key: false,
    ...(nextIsLocal || previousIsLocal || wasDefaultUrl ? { base_url: nextIsLocal ? '' : next.baseUrl } : {}),
    ...(nextIsLocal || previousIsLocal || !draft.model.trim() || draft.model.trim() === previous?.model
      ? { model: provider === 'none' ? '' : next.model } : {}),
  };
}

type Drafts = Record<ModelTarget, ModelEndpointInput & { api_key_configured: boolean }>;
type ProtocolDrafts = Partial<Record<ModelTarget, Partial<Record<ModelEndpointInput['provider'], Pick<ModelEndpointInput, 'base_url' | 'model'>>>>>;
type Notice = { message: string; requestId?: string };

function toDrafts(settings: ModelConfiguration): Drafts {
  const convert = (target: ModelTarget) => ({ ...settings[target], api_key: '', clear_api_key: false });
  return { generation: convert('generation'), embedding: convert('embedding'), rerank: convert('rerank') };
}

function toInput(drafts: Drafts): ModelConfigurationInput {
  const convert = (target: ModelTarget): ModelEndpointInput => {
    const draft = drafts[target];
    return {
      provider: draft.provider, base_url: draft.base_url.trim(), model: draft.model.trim(),
      api_key: draft.clear_api_key ? '' : draft.api_key || null,
      clear_api_key: draft.clear_api_key,
    };
  };
  return { generation: convert('generation'), embedding: convert('embedding'), rerank: convert('rerank') };
}

function noticeFrom(error: unknown): Notice {
  return {
    message: error instanceof Error ? error.message : '操作未完成，请稍后重试。',
    requestId: error instanceof ApiError ? error.requestId : undefined,
  };
}

export function ModelSettings({ onClose, onSaved }: {
  onClose: () => void;
  onSaved: (settings: ModelConfiguration) => void | Promise<void>;
}) {
  const panel = useRef<HTMLDivElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const active = useRef(true);
  const busyRef = useRef(false);
  const version = useRef(0);
  const savedConnections = useRef<ModelConfiguration | null>(null);
  const protocolDrafts = useRef<ProtocolDrafts>({});
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const [drafts, setDrafts] = useState<Drafts | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<ModelTarget | 'save' | `catalog:${ModelCatalogTarget}` | null>(null);
  const [error, setError] = useState<Notice | null>(null);
  const [success, setSuccess] = useState('');
  const [needsRebuild, setNeedsRebuild] = useState(false);
  const [testResults, setTestResults] = useState<Partial<Record<ModelTarget, number>>>({});
  const [catalogs, setCatalogs] = useState<Partial<Record<ModelCatalogTarget, ModelCatalog>>>({});
  const [visibleKeys, setVisibleKeys] = useState<Partial<Record<ModelTarget, boolean>>>({});

  useEffect(() => {
    active.current = true;
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeButton.current?.focus();
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (!busyRef.current) closeRef.current();
      }
      if (event.key === 'Tab') {
        const controls = panel.current?.querySelectorAll<HTMLElement>('button:not(:disabled), input:not(:disabled), select:not(:disabled), [tabindex="0"]');
        if (!controls?.length) return;
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (event.shiftKey && (document.activeElement === first || !panel.current?.contains(document.activeElement))) {
          event.preventDefault(); last.focus();
        } else if (!event.shiftKey && (document.activeElement === last || !panel.current?.contains(document.activeElement))) {
          event.preventDefault(); first.focus();
        }
      }
    };
    document.addEventListener('keydown', handleKey);
    return () => {
      active.current = false;
      version.current += 1;
      document.body.style.overflow = previousOverflow;
      document.removeEventListener('keydown', handleKey);
      previousFocus?.focus();
    };
  }, []);

  const load = async () => {
    const currentVersion = ++version.current;
    setLoading(true);
    setError(null);
    try {
      const settings = await api.modelSettings();
      if (!active.current || currentVersion !== version.current) return;
      savedConnections.current = settings;
      protocolDrafts.current = {};
      setDrafts(toDrafts(settings));
      setCatalogs({});
      setNeedsRebuild(settings.index_requires_rebuild);
    } catch (failure) {
      if (active.current && currentVersion === version.current) setError(noticeFrom(failure));
    } finally {
      if (active.current && currentVersion === version.current) setLoading(false);
    }
  };

  useEffect(() => { void load(); }, []);

  const update = (target: ModelTarget, changes: Partial<Drafts[ModelTarget]>) => {
    version.current += 1;
    setDrafts((current) => current ? { ...current, [target]: { ...current[target], ...changes } } : current);
    setError(null);
    setSuccess('');
    setTestResults({});
    if (target !== 'rerank' && ['provider', 'base_url', 'api_key', 'clear_api_key'].some((key) => key in changes)) {
      setCatalogs((current) => {
        const next = { ...current };
        delete next[target];
        return next;
      });
    }
  };

  const listModels = async (target: ModelCatalogTarget) => {
    if (!drafts || busyRef.current) return;
    busyRef.current = true;
    setBusy(`catalog:${target}`);
    setError(null);
    setSuccess('');
    setCatalogs((current) => {
      const next = { ...current };
      delete next[target];
      return next;
    });
    const currentVersion = version.current;
    try {
      const result = await api.listModels(toInput(drafts)[target], target);
      if (active.current && currentVersion === version.current) {
        setCatalogs((current) => ({ ...current, [target]: result }));
      }
    } catch (failure) {
      if (active.current && currentVersion === version.current) setError(noticeFrom(failure));
    } finally {
      busyRef.current = false;
      if (active.current) setBusy(null);
    }
  };

  const runTest = async (target: ModelTarget) => {
    if (!drafts || busyRef.current) return;
    busyRef.current = true;
    setBusy(target);
    setError(null);
    setSuccess('');
    setTestResults((current) => {
      const next = { ...current };
      delete next[target];
      return next;
    });
    const currentVersion = version.current;
    try {
      const result = await api.testModelConnection(toInput(drafts), target);
      if (active.current && currentVersion === version.current) {
        setTestResults((current) => ({ ...current, [target]: result.duration_ms }));
      }
    } catch (failure) {
      if (active.current && currentVersion === version.current) setError(noticeFrom(failure));
    } finally {
      busyRef.current = false;
      if (active.current) setBusy(null);
    }
  };

  const save = async (event: FormEvent) => {
    event.preventDefault();
    if (!drafts || busyRef.current) return;
    busyRef.current = true;
    setBusy('save');
    setError(null);
    setSuccess('');
    try {
      const settings = await api.saveModelSettings(toInput(drafts));
      if (!active.current) return;
      savedConnections.current = settings;
      protocolDrafts.current = {};
      setDrafts(toDrafts(settings));
      setNeedsRebuild(settings.index_requires_rebuild);
      setTestResults({});
      setCatalogs({});
      setVisibleKeys({});
      setSuccess('模型配置已保存并生效。');
      await onSaved(settings);
    } catch (failure) {
      if (active.current) setError(noticeFrom(failure));
    } finally {
      busyRef.current = false;
      if (active.current) setBusy(null);
    }
  };

  return (
    <div
      className="settings-overlay"
      onClick={(event) => { if (event.target === event.currentTarget && !busyRef.current) onClose(); }}
      onDragOver={(event) => event.stopPropagation()}
      onDrop={(event) => { event.preventDefault(); event.stopPropagation(); }}
    >
      <div ref={panel} className="settings-panel" role="dialog" aria-modal="true" aria-labelledby="model-settings-title" aria-describedby="model-settings-description">
        <div className="settings-heading"><div><span className="eyebrow">MODEL CONNECTIONS</span><h2 id="model-settings-title"><Settings2 size={20} />模型设置</h2></div><button ref={closeButton} type="button" className="icon-button" aria-label="关闭模型设置" disabled={busy !== null} onClick={onClose}><X size={19} /></button></div>
        <p id="model-settings-description" className="settings-intro">分别连接回答、向量和重排模型。回答支持 Ollama、OpenAI Chat / Responses、Anthropic 和 Gemini；按服务商提供的协议填写地址、模型名与密钥。</p>
        <p className="settings-privacy">密钥仅在本机保存，不回显。相同服务类型和地址下，留空保留已配置密钥；更换服务时需重新填写。连接测试会发送固定测试文本。</p>
        {loading && <p className="settings-loading" role="status"><LoaderCircle size={17} className="spin" />正在读取模型配置…</p>}
        {error && <div className="settings-error" role="alert"><p>{error.message}</p>{error.requestId && <small>请求编号：<code>{error.requestId}</code></small>}{!drafts && !loading && <button type="button" onClick={() => void load()}>重新读取配置</button>}</div>}
        {success && <p className="settings-success" role="status"><Check size={16} />{success}</p>}
        {needsRebuild && <p className="settings-rebuild" role="status">当前向量索引需要重建。保存后关闭此面板，在工作台点击“重建索引”，完成后再上传或提问。</p>}
        {drafts && !loading && <form onSubmit={(event) => void save(event)}>
          <div className="settings-connections">{targets.map(({ id, title, description }) => {
            const draft = drafts[id];
            const isRemote = draft.provider !== 'none' && draft.provider !== 'cross_encoder' && draft.provider !== 'fastembed';
            const needsModel = draft.provider !== 'none';
            const catalog = id !== 'rerank' ? catalogs[id] : undefined;
            const protocol = id === 'generation' ? generationProtocols.find((option) => option.id === draft.provider) : undefined;
            const saved = savedConnections.current?.[id];
            const canKeepKey = draft.api_key_configured && draft.provider === saved?.provider
              && draft.base_url.trim().replace(/\/+$/, '') === saved.base_url.trim().replace(/\/+$/, '');
            const keyHelp = canKeepKey ? '已有密钥已隐藏；输入新值可替换。'
              : draft.api_key_configured ? '服务已更换，旧密钥不会发送；需要鉴权时请重新填写。' : '当前未配置密钥。';
            return <fieldset key={id} className="model-connection" disabled={busy !== null}>
              <legend>{title}</legend><p>{description}</p>
              <label htmlFor={`${id}-provider`}>服务类型<select id={`${id}-provider`} value={draft.provider} onChange={(event) => {
                const provider = event.target.value as ModelEndpointInput['provider'];
                const previousDrafts = protocolDrafts.current[id] ?? {};
                // Preserve form work while switching; credentials are always cleared.
                protocolDrafts.current[id] = { ...previousDrafts, [draft.provider]: { base_url: draft.base_url, model: draft.model } };
                update(id, { ...protocolChange(id, draft, provider), ...previousDrafts[provider] });
              }}>{id === 'rerank' ? <><option value="none">不启用重排</option><option value="cohere">Cohere 兼容 API</option><option value="cross_encoder">本地 CrossEncoder</option></> : id === 'generation' ? generationProtocols.map((option) => <option key={option.id} value={option.id}>{option.label}</option>) : <><option value="ollama">Ollama（本机 / 自建）</option><option value="openai">OpenAI 兼容 API（自建 / 云端）</option><option value="fastembed">本机中文小模型（CPU，无需 API Key）</option></>}</select></label>
              {draft.provider === 'fastembed' && <p>使用中文小型向量模型在本机 CPU 上检索。首次使用需下载模型，之后可离线运行；无需启动 Ollama。</p>}
              {isRemote && <label htmlFor={`${id}-url`}>服务地址<input id={`${id}-url`} aria-label="服务地址" aria-describedby={`${id}-url-help`} type="url" required value={draft.base_url} onChange={(event) => update(id, { base_url: event.target.value })} placeholder={protocol?.baseUrl ?? (draft.provider === 'ollama' ? 'http://127.0.0.1:11434' : draft.provider === 'cohere' ? 'https://api.cohere.com/v2' : 'http://127.0.0.1:1234/v1')} autoComplete="off" /><small id={`${id}-url-help`}>{protocol?.help ?? (draft.provider === 'openai' ? '填写 API 根地址，例如 http://127.0.0.1:1234/v1；应用追加 /embeddings。' : draft.provider === 'ollama' ? '例如 http://127.0.0.1:11434，不需要 /api 后缀。' : '填写支持 /rerank 的 API 根地址。')}</small></label>}
              {needsModel && <label htmlFor={`${id}-model`}>模型名称<input id={`${id}-model`} required value={draft.model} onChange={(event) => update(id, { model: event.target.value })} placeholder={protocol ? `例如 ${protocol.model}，以服务实际开放的模型为准` : id === 'embedding' ? '例如 bge-m3 或向量模型 ID' : '重排模型 ID 或本地模型路径'} autoComplete="off" /></label>}
              {isRemote && <><label htmlFor={`${id}-key`}>API Key<span className="settings-key-input-wrap"><input id={`${id}-key`} aria-label="API Key" aria-describedby={`${id}-key-help`} type={visibleKeys[id] ? 'text' : 'password'} value={draft.api_key ?? ''} disabled={draft.clear_api_key} onChange={(event) => update(id, { api_key: event.target.value })} placeholder={canKeepKey ? '已配置，留空保留' : draft.api_key_configured ? '服务已更换，请重新填写' : '无鉴权服务可留空'} autoComplete="new-password" spellCheck={false} /><button type="button" className="settings-key-toggle" aria-label={visibleKeys[id] ? `隐藏${title}密钥` : `显示${title}密钥`} aria-pressed={Boolean(visibleKeys[id])} disabled={draft.clear_api_key} onClick={() => setVisibleKeys((current) => ({ ...current, [id]: !current[id] }))}>{visibleKeys[id] ? <EyeOff size={15} /> : <Eye size={15} />}</button></span><small id={`${id}-key-help`}>{keyHelp}</small></label>{draft.api_key_configured && <label className="settings-clear-key"><input type="checkbox" checked={draft.clear_api_key ?? false} onChange={(event) => update(id, { clear_api_key: event.target.checked, api_key: '' })} />清除已保存的密钥</label>}</>}
              {catalog && <div className="settings-catalog">
                {catalog.models.length > 0 && <label htmlFor={`${id}-available-model`}>可用模型<select id={`${id}-available-model`} value={catalog.models.some((model) => model.id === draft.model) ? draft.model : ''} onChange={(event) => { if (event.target.value) update(id, { model: event.target.value }); }}>
                  <option value="">选择模型，或在上方手动填写</option>
                  {catalog.models.map((model) => <option key={model.id} value={model.id}>{model.id}</option>)}
                </select></label>}
                <p role="status">{catalog.models.length === 0 ? '服务未返回可用模型，可继续手动填写模型名称。' : catalog.truncated ? '列表未全部加载，可选择已返回的模型或手动填写。' : `已获取 ${catalog.models.length} 个模型。选择后可测试连接并保存。`}</p>
              </div>}
              {needsModel && <div className="settings-test-row">
                {id !== 'rerank' && <button type="button" className="settings-test" onClick={() => void listModels(id)}>{busy === `catalog:${id}` && <LoaderCircle size={14} className="spin" />}{busy === `catalog:${id}` ? '正在获取…' : '获取模型列表'}</button>}
                <button type="button" className="settings-test" onClick={() => void runTest(id)}>{busy === id && <LoaderCircle size={14} className="spin" />}{busy === id ? '正在测试…' : '测试连接'}</button>{testResults[id] !== undefined && <span role="status"><Check size={14} />连接正常 · {testResults[id]!.toFixed(0)} ms</span>}
              </div>}
            </fieldset>;
          })}</div>
          <div className="settings-footer"><span>保存立即生效，下次启动继续使用。</span><button className="settings-save" type="submit" disabled={busy !== null}>{busy === 'save' && <LoaderCircle size={15} className="spin" />}{busy === 'save' ? '正在保存…' : '保存模型配置'}</button></div>
        </form>}
      </div>
    </div>
  );
}
