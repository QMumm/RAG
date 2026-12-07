import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError, type ModelConfigurationInput } from './api';

afterEach(() => vi.restoreAllMocks());

describe('API error contract', () => {
  it('includes only nonempty follow-up history and preserves cancellation and document scope', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response(JSON.stringify({ answer: 'answer', sources: [] }), { status: 200 }));
    const controller = new AbortController();
    const history = [{ question: '什么是 RRF？', answer: '排名融合。' }];
    await api.query('它是什么意思？', ['book'], controller.signal, history);
    await api.query('独立问题', undefined, controller.signal, []);
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({ question: '它是什么意思？', top_k: 5, include_debug: true, document_ids: ['book'], history });
    expect(fetchMock.mock.calls[0][1]?.signal).toBe(controller.signal);
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body))).not.toHaveProperty('history');
  });
  it('forwards cancellation to fetch without reporting a connection failure', async () => {
    const controller = new AbortController();
    const canceled = new DOMException('Request canceled', 'AbortError');
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation((_input, init) => {
      expect(init?.signal).toBe(controller.signal);
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(canceled));
      });
    });
    const result = api.query('stop this question', ['book'], controller.signal);
    const assertion = expect(result).rejects.toBe(canceled);
    controller.abort();
    await assertion;
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it.each([200, 502])('preserves cancellation while reading an HTTP %s response body', async (status) => {
    const controller = new AbortController();
    const canceled = new DOMException('Body canceled', 'AbortError');
    const response = new Response('{}', { status });
    vi.spyOn(response, 'json').mockImplementation(async () => {
      controller.abort();
      throw canceled;
    });
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(response);
    await expect(api.query('question', undefined, controller.signal)).rejects.toBe(canceled);
  });

  it('sends an explicit document scope without treating an empty list as all documents', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response(JSON.stringify({ answer: 'answer', sources: [], debug: null }), { status: 200 }));
    await api.query('all');
    await api.query('selected', ['doc-2', 'doc-1']);
    await api.query('empty', []);
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({ question: 'all', top_k: 5, include_debug: true });
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body)).document_ids).toEqual(['doc-2', 'doc-1']);
    expect(JSON.parse(String(fetchMock.mock.calls[2][1]?.body)).document_ids).toEqual([]);
  });

  it('requests models only for the selected connection and preserves catalog diagnostics', async () => {
    const connection = { provider: 'openai' as const, base_url: 'https://gateway.test/v1', model: '', api_key: 'draft-key' };
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response(JSON.stringify({
      target: 'generation', models: [{ id: 'available-chat' }], truncated: false,
    }), { status: 200 })).mockResolvedValueOnce(new Response(JSON.stringify({
      code: 'PROVIDER_UNAVAILABLE', detail: '回答生成：获取模型列表失败，鉴权失败。', request_id: 'catalog-request',
    }), { status: 502 }));
    await expect(api.listModels(connection, 'generation')).resolves.toMatchObject({ models: [{ id: 'available-chat' }] });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/v1/model-settings/models');
    expect(init?.method).toBe('POST');
    expect(JSON.parse(String(init?.body))).toEqual({ target: 'generation', connection });
    await expect(api.listModels(connection, 'generation')).rejects.toMatchObject({
      message: '回答生成：获取模型列表失败，鉴权失败。', requestId: 'catalog-request',
    });
  });

  it('sends model settings and the selected test target without storing credentials in the browser', async () => {
    const settings: ModelConfigurationInput = {
      generation: { provider: 'openai', base_url: 'http://localhost:1234/v1', model: 'chat', api_key: 'test-api-key' },
      embedding: { provider: 'ollama', base_url: 'http://localhost:11434', model: 'bge-m3', api_key: null },
      rerank: { provider: 'none', base_url: '', model: '' },
    };
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('{}', { status: 200 }));
    await api.saveModelSettings(settings);
    await api.testModelConnection(settings, 'embedding');
    expect(fetchMock.mock.calls[0][0]).toBe('/api/v1/model-settings');
    expect(fetchMock.mock.calls[0][1]?.method).toBe('PUT');
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual(settings);
    expect(fetchMock.mock.calls[1][0]).toBe('/api/v1/model-settings/test');
    expect(fetchMock.mock.calls[1][1]?.method).toBe('POST');
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body))).toEqual({ ...settings, target: 'embedding' });
    expect(localStorage.getItem('api_key')).toBeNull();
  });

  it('localizes model configuration failures without displaying the upstream detail', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({
      code: 'MODEL_SETTINGS_INVALID', detail: 'private backend detail', request_id: 'settings-validation',
    }), { status: 422 }));
    await expect(api.modelSettings()).rejects.toMatchObject({
      code: 'MODEL_SETTINGS_INVALID', requestId: 'settings-validation',
      message: expect.stringContaining('模型配置无效'),
    });
  });

  it('localizes stable codes and keeps the server request identifier', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({
      detail: 'upstream details must not replace localized guidance',
      code: 'PROVIDER_UNAVAILABLE', request_id: 'request-body-id',
    }), { status: 502, headers: { 'X-Request-ID': 'request-header-id' } }));

    const error = await api.query('question').catch((value: unknown) => value);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: 'PROVIDER_UNAVAILABLE', status: 502, requestId: 'request-body-id' });
    expect((error as ApiError).message).toContain('检查 Ollama');
    expect((error as ApiError).message).not.toContain('upstream details');
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('preserves the diagnostic guidance returned by a model connection test', async () => {
    const detail = '回答生成连接失败：当前密钥或分组无法使用该模型，请选择服务实际开放的模型。（上游 HTTP 404）';
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({
      detail, code: 'PROVIDER_UNAVAILABLE', request_id: 'model-not-found',
    }), { status: 502 }));
    const configuration: ModelConfigurationInput = {
      generation: { provider: 'openai', base_url: 'http://localhost:1234/v1', model: 'chat' },
      embedding: { provider: 'ollama', base_url: 'http://localhost:11434', model: 'bge-m3' },
      rerank: { provider: 'none', base_url: '', model: '' },
    };
    await expect(api.testModelConnection(configuration, 'generation')).rejects.toMatchObject({
      message: detail, code: 'PROVIDER_UNAVAILABLE', requestId: 'model-not-found',
    });
  });

  it('preserves legacy string details', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ detail: '服务暂时不可用' }), { status: 503 }));
    await expect(api.health()).rejects.toMatchObject({ message: '服务暂时不可用', code: 'HTTP_ERROR', status: 503 });
  });

  it('renders legacy validation arrays as text', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ detail: [
      { loc: ['body', 'question'], msg: 'String should have at least 1 character', input: { private: 'value' } },
      { msg: 'Invalid top_k' }, { invalid: 'entry' },
    ] }), { status: 422 }));
    await expect(api.query('')).rejects.toMatchObject({
      message: '请求参数有误：String should have at least 1 character；Invalid top_k',
    });
  });

  it('keeps the HTTP status and header request ID for non-JSON failures', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('<h1>Bad gateway</h1>', {
      status: 502, headers: { 'X-Request-ID': 'proxy-id' },
    }));
    await expect(api.health()).rejects.toMatchObject({ message: '请求失败（502）', status: 502, requestId: 'proxy-id' });
  });

  it('provides typed connection failures without retrying a write', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new TypeError('Failed to fetch'));
    await expect(api.upload(new File(['hello'], 'lesson.txt'))).rejects.toMatchObject({ code: 'NETWORK_ERROR', status: 0 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('handles an empty successful delete response', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(null, { status: 204 }));
    await expect(api.remove('doc-1')).resolves.toBeUndefined();
  });

  it('does not stringify unknown error objects or inherited code names', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({
      detail: { msg: 'not a supported detail shape' }, code: 'constructor',
    }), { status: 500 }));
    await expect(api.health()).rejects.toMatchObject({ message: '请求失败（500）' });
  });

  it('reports malformed successful JSON with its request identifier', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('invalid-json', {
      status: 200, headers: { 'X-Request-ID': 'bad-json' },
    }));
    await expect(api.health()).rejects.toMatchObject({ code: 'HTTP_ERROR', requestId: 'bad-json', message: '服务返回的数据无法读取。请稍后重试。' });
  });
});
