import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { api, ApiError, type ModelCatalog, type ModelConfiguration, type ModelConnectionResult } from './api';
import { ModelSettings } from './ModelSettings';
import App from './App';

const settings: ModelConfiguration = {
  generation: { provider: 'openai', base_url: 'http://127.0.0.1:1234/v1', model: 'local-chat', api_key_configured: true },
  embedding: { provider: 'ollama', base_url: 'http://127.0.0.1:11434', model: 'bge-m3', api_key_configured: true },
  rerank: { provider: 'none', base_url: 'https://api.cohere.com/v2', model: 'rerank-model', api_key_configured: false },
  index_requires_rebuild: false,
};

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

async function showSettings() {
  vi.spyOn(api, 'modelSettings').mockResolvedValue(settings);
  const onSaved = vi.fn();
  const onClose = vi.fn();
  render(<ModelSettings onSaved={onSaved} onClose={onClose} />);
  const generation = await screen.findByRole('group', { name: '回答生成' });
  const embedding = screen.getByRole('group', { name: '向量模型' });
  return { generation: within(generation), embedding: within(embedding), onSaved, onClose };
}

describe('Model settings', () => {
  it('loads models with a blank model name, allows selection, and clears the list when credentials change', async () => {
    const list = vi.spyOn(api, 'listModels').mockResolvedValue({ target: 'generation', models: [{ id: 'allowed-chat' }, { id: 'other-chat' }], truncated: false });
    const save = vi.spyOn(api, 'saveModelSettings');
    const test = vi.spyOn(api, 'testModelConnection');
    const { generation } = await showSettings();
    fireEvent.change(generation.getByLabelText('模型名称'), { target: { value: '' } });
    await userEvent.click(generation.getByRole('button', { name: '获取模型列表' }));
    expect(list).toHaveBeenCalledWith(expect.objectContaining({ provider: 'openai', model: '', api_key: null }), 'generation');
    const selector = await generation.findByLabelText('可用模型');
    await userEvent.selectOptions(selector, 'allowed-chat');
    expect(generation.getByLabelText('模型名称')).toHaveValue('allowed-chat');
    expect(selector).toHaveValue('allowed-chat');
    expect(save).not.toHaveBeenCalled();
    expect(test).not.toHaveBeenCalled();
    fireEvent.change(generation.getByLabelText('API Key'), { target: { value: 'replacement-key' } });
    expect(generation.queryByLabelText('可用模型')).not.toBeInTheDocument();
  });

  it('blocks concurrent model actions and discards catalog results after a connection edit', async () => {
    let finish!: (value: ModelCatalog) => void;
    const list = vi.spyOn(api, 'listModels').mockReturnValue(new Promise((resolve) => { finish = resolve; }));
    const { generation, embedding } = await showSettings();
    await userEvent.click(generation.getByRole('button', { name: '获取模型列表' }));
    expect(screen.getByRole('button', { name: '保存模型配置' })).toBeDisabled();
    expect(embedding.getByRole('button', { name: '获取模型列表' })).toBeDisabled();
    expect(generation.getByRole('button', { name: '测试连接' })).toBeDisabled();
    fireEvent.change(generation.getByLabelText('服务地址'), { target: { value: 'https://new.test/v1' } });
    await act(async () => { finish({ target: 'generation', models: [{ id: 'old-service-model' }], truncated: false }); });
    expect(generation.queryByLabelText('可用模型')).not.toBeInTheDocument();
    expect(generation.queryByText('old-service-model')).not.toBeInTheDocument();
    expect(list).toHaveBeenCalledTimes(1);
  });

  it('keeps catalogs independent, supports local embedding discovery, and invalidates a changed protocol', async () => {
    const list = vi.spyOn(api, 'listModels')
      .mockResolvedValueOnce({ target: 'generation', models: [{ id: 'available-chat' }], truncated: false })
      .mockResolvedValueOnce({ target: 'embedding', models: [{ id: 'BAAI/bge-small-zh-v1.5' }], truncated: false });
    const { generation, embedding } = await showSettings();
    await userEvent.click(generation.getByRole('button', { name: '获取模型列表' }));
    expect(await generation.findByLabelText('可用模型')).toBeInTheDocument();
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'fastembed' } });
    await userEvent.click(embedding.getByRole('button', { name: '获取模型列表' }));
    expect(await embedding.findByLabelText('可用模型')).toHaveValue('BAAI/bge-small-zh-v1.5');
    expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ provider: 'fastembed', base_url: '', api_key: null }), 'embedding');
    expect(generation.getByLabelText('可用模型')).toBeInTheDocument();
    expect(within(screen.getByRole('group', { name: '候选重排' })).queryByRole('button', { name: '获取模型列表' })).not.toBeInTheDocument();
    fireEvent.change(generation.getByLabelText('服务类型'), { target: { value: 'anthropic' } });
    expect(generation.queryByLabelText('可用模型')).not.toBeInTheDocument();
    expect(embedding.getByLabelText('可用模型')).toBeInTheDocument();
  });

  it('tests and saves the selected model and requires a new catalog for the saved connection', async () => {
    vi.spyOn(api, 'listModels').mockResolvedValue({ target: 'generation', models: [{ id: 'selected-chat' }], truncated: false });
    const test = vi.spyOn(api, 'testModelConnection').mockResolvedValue({ status: 'ok', target: 'generation', duration_ms: 7 });
    const save = vi.spyOn(api, 'saveModelSettings').mockResolvedValue({
      ...settings, generation: { ...settings.generation, model: 'selected-chat' },
    });
    const { generation } = await showSettings();
    await userEvent.click(generation.getByRole('button', { name: '获取模型列表' }));
    await userEvent.selectOptions(await generation.findByLabelText('可用模型'), 'selected-chat');
    await userEvent.click(generation.getByRole('button', { name: '测试连接' }));
    expect(test).toHaveBeenCalledWith(expect.objectContaining({ generation: expect.objectContaining({ model: 'selected-chat' }) }), 'generation');
    await userEvent.click(screen.getByRole('button', { name: '保存模型配置' }));
    expect(save).toHaveBeenCalledWith(expect.objectContaining({ generation: expect.objectContaining({ model: 'selected-chat' }) }));
    expect(await screen.findByText('模型配置已保存并生效。')).toBeInTheDocument();
    expect(generation.getByLabelText('模型名称')).toHaveValue('selected-chat');
    expect(generation.queryByLabelText('可用模型')).not.toBeInTheDocument();
  });

  it('keeps manual model entry available for an empty list, partial list, and catalog failure', async () => {
    const list = vi.spyOn(api, 'listModels')
      .mockResolvedValueOnce({ target: 'generation', models: [], truncated: false })
      .mockResolvedValueOnce({ target: 'generation', models: [{ id: 'first-model' }], truncated: true })
      .mockRejectedValueOnce(new ApiError('获取模型列表失败：服务不提供此接口。', 'PROVIDER_UNAVAILABLE', 502, 'catalog-id'));
    const { generation } = await showSettings();
    await userEvent.click(generation.getByRole('button', { name: '获取模型列表' }));
    expect(await generation.findByText(/服务未返回可用模型/)).toBeInTheDocument();
    await userEvent.click(generation.getByRole('button', { name: '获取模型列表' }));
    expect(await generation.findByText(/列表未全部加载/)).toBeInTheDocument();
    await userEvent.click(generation.getByRole('button', { name: '获取模型列表' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('catalog-id');
    expect(generation.queryByLabelText('可用模型')).not.toBeInTheDocument();
    await userEvent.clear(generation.getByLabelText('模型名称'));
    await userEvent.type(generation.getByLabelText('模型名称'), 'manual-model');
    expect(generation.getByLabelText('模型名称')).toHaveValue('manual-model');
    expect(list).toHaveBeenCalledTimes(3);
  });

  it.each([
    ['openai_responses', '/responses'],
    ['anthropic', '/messages'],
    ['gemini', ':generateContent'],
  ])('tests the %s generation protocol while preserving a custom gateway', async (provider, endpoint) => {
    const test = vi.spyOn(api, 'testModelConnection').mockResolvedValue({ status: 'ok', target: 'generation', duration_ms: 12 });
    const { generation, embedding } = await showSettings();
    await userEvent.type(generation.getByLabelText('API Key'), 'previous-draft-key');
    fireEvent.change(generation.getByLabelText('服务类型'), { target: { value: provider } });
    expect(generation.getByLabelText('服务类型')).toHaveValue(provider);
    expect(generation.getByLabelText('服务地址')).toHaveValue(settings.generation.base_url);
    expect(generation.getByLabelText('API Key')).toHaveValue('');
    expect(generation.getByText(new RegExp(endpoint))).toBeInTheDocument();
    expect(within(embedding.getByLabelText('服务类型')).queryByRole('option', { name: /Responses|Anthropic|Gemini/ })).not.toBeInTheDocument();
    await userEvent.type(generation.getByLabelText('API Key'), 'new-protocol-key');
    await userEvent.click(generation.getByRole('button', { name: '测试连接' }));
    expect(test).toHaveBeenCalledWith(expect.objectContaining({
      generation: expect.objectContaining({ provider, base_url: settings.generation.base_url, api_key: 'new-protocol-key' }),
    }), 'generation');
  });

  it('uses the selected native service address when replacing a built-in default', async () => {
    vi.spyOn(api, 'modelSettings').mockResolvedValue({
      ...settings, generation: { ...settings.generation, base_url: 'https://api.openai.com/v1', model: 'gpt-4o-mini' },
    });
    render(<ModelSettings onSaved={vi.fn()} onClose={vi.fn()} />);
    const generation = within(await screen.findByRole('group', { name: '回答生成' }));
    fireEvent.change(generation.getByLabelText('服务类型'), { target: { value: 'anthropic' } });
    expect(generation.getByLabelText('服务地址')).toHaveValue('https://api.anthropic.com/v1');
    expect(generation.getByLabelText('模型名称')).toHaveValue('claude-sonnet-4-5');
    fireEvent.change(generation.getByLabelText('服务类型'), { target: { value: 'gemini' } });
    expect(generation.getByLabelText('服务地址')).toHaveValue('https://generativelanguage.googleapis.com/v1beta');
    expect(generation.getByLabelText('模型名称')).toHaveValue('gemini-2.5-flash');
  });

  it('explains that changing the service requires its key again and recognizes the saved service when restored', async () => {
    const { generation } = await showSettings();
    const key = generation.getByLabelText('API Key');
    expect(key).toHaveAttribute('placeholder', '已配置，留空保留');
    fireEvent.change(generation.getByLabelText('服务类型'), { target: { value: 'ollama' } });
    expect(key).toHaveAttribute('placeholder', '服务已更换，请重新填写');
    expect(generation.getByText(/旧密钥不会发送/)).toBeInTheDocument();
    fireEvent.change(generation.getByLabelText('服务类型'), { target: { value: 'openai' } });
    expect(key).toHaveAttribute('placeholder', '已配置，留空保留');
    fireEvent.change(generation.getByLabelText('服务地址'), { target: { value: 'http://127.0.0.1:9999/v1' } });
    expect(key).toHaveAttribute('placeholder', '服务已更换，请重新填写');
    fireEvent.change(generation.getByLabelText('服务地址'), { target: { value: settings.generation.base_url + '/' } });
    expect(key).toHaveAttribute('placeholder', '已配置，留空保留');
  });

  it('offers a CPU embedding model without requesting a service URL or key', async () => {
    const test = vi.spyOn(api, 'testModelConnection').mockResolvedValue({ status: 'ok', target: 'embedding', duration_ms: 42 });
    const { embedding } = await showSettings();
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'fastembed' } });
    expect(embedding.getByLabelText('模型名称')).toHaveValue('BAAI/bge-small-zh-v1.5');
    expect(embedding.queryByLabelText('服务地址')).not.toBeInTheDocument();
    expect(embedding.queryByLabelText('API Key')).not.toBeInTheDocument();
    await userEvent.click(embedding.getByRole('button', { name: '测试连接' }));
    expect(test).toHaveBeenCalledWith(expect.objectContaining({
      embedding: expect.objectContaining({ provider: 'fastembed', model: 'BAAI/bge-small-zh-v1.5' }),
    }), 'embedding');
  });

  it('saves independent endpoint credentials, explicitly clears a key, and clears the typed key after success', async () => {
    const saved: ModelConfiguration = { ...settings, embedding: { ...settings.embedding, api_key_configured: false }, index_requires_rebuild: true };
    const save = vi.spyOn(api, 'saveModelSettings').mockResolvedValue(saved);
    const { generation, embedding, onSaved } = await showSettings();
    const key = generation.getByLabelText('API Key');
    expect(key).toHaveAttribute('type', 'password');
    expect(key).toHaveValue('');
    expect(key).toHaveAttribute('placeholder', '已配置，留空保留');
    await userEvent.clear(generation.getByLabelText('服务地址'));
    await userEvent.type(generation.getByLabelText('服务地址'), 'http://127.0.0.1:9000/v1');
    await userEvent.type(key, 'new-test-key');
    await userEvent.click(embedding.getByLabelText('清除已保存的密钥'));
    expect(embedding.getByLabelText('API Key')).toBeDisabled();
    await userEvent.click(screen.getByRole('button', { name: '保存模型配置' }));
    expect(save).toHaveBeenCalledWith({
      generation: { provider: 'openai', base_url: 'http://127.0.0.1:9000/v1', model: 'local-chat', api_key: 'new-test-key', clear_api_key: false },
      embedding: { provider: 'ollama', base_url: 'http://127.0.0.1:11434', model: 'bge-m3', api_key: '', clear_api_key: true },
      rerank: { provider: 'none', base_url: 'https://api.cohere.com/v2', model: 'rerank-model', api_key: null, clear_api_key: false },
    });
    expect(onSaved).toHaveBeenCalledWith(saved);
    expect(await screen.findByText('模型配置已保存并生效。')).toBeInTheDocument();
    expect(screen.getByText(/当前向量索引需要重建/)).toBeInTheDocument();
    expect(generation.getByLabelText('API Key')).toHaveValue('');
    expect(embedding.queryByLabelText('清除已保存的密钥')).not.toBeInTheDocument();
    expect(localStorage.getItem('api_key')).toBeNull();
  });

  it('tests only the selected target, blocks concurrent actions, and invalidates old test results on edits', async () => {
    let finish!: (value: ModelConnectionResult) => void;
    const test = vi.spyOn(api, 'testModelConnection').mockReturnValue(new Promise((resolve) => { finish = resolve; }));
    const save = vi.spyOn(api, 'saveModelSettings');
    const { generation, embedding } = await showSettings();
    await userEvent.click(generation.getByRole('button', { name: '测试连接' }));
    expect(generation.getByLabelText('服务地址')).toBeDisabled();
    expect(embedding.getByRole('button', { name: '测试连接' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '保存模型配置' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '关闭模型设置' })).toBeDisabled();
    await userEvent.click(generation.getByRole('button', { name: '正在测试…' }));
    expect(test).toHaveBeenCalledTimes(1);
    expect(test.mock.calls[0][1]).toBe('generation');
    expect(test.mock.calls[0][0].generation.api_key).toBeNull();
    await act(async () => { finish({ status: 'ok', target: 'generation', duration_ms: 42 }); });
    expect(await screen.findByText('连接正常 · 42 ms')).toBeInTheDocument();
    expect(save).not.toHaveBeenCalled();
    fireEvent.change(generation.getByLabelText('模型名称'), { target: { value: 'new-chat' } });
    expect(screen.queryByText(/连接正常/)).not.toBeInTheDocument();
  });

  it('ignores a test response if the tested configuration was changed', async () => {
    let finish!: (value: ModelConnectionResult) => void;
    vi.spyOn(api, 'testModelConnection').mockReturnValue(new Promise((resolve) => { finish = resolve; }));
    const { generation } = await showSettings();
    await userEvent.click(generation.getByRole('button', { name: '测试连接' }));
    // A programmatic update must not attribute an older request to a newer draft.
    fireEvent.change(generation.getByLabelText('服务地址'), { target: { value: 'http://127.0.0.1:10000/v1' } });
    await act(async () => { finish({ status: 'ok', target: 'generation', duration_ms: 20 }); });
    expect(screen.queryByText(/连接正常/)).not.toBeInTheDocument();
  });

  it('removes a previous success while retesting and after the retest fails', async () => {
    const test = vi.spyOn(api, 'testModelConnection')
      .mockResolvedValueOnce({ status: 'ok', target: 'generation', duration_ms: 35 })
      .mockRejectedValueOnce(new ApiError('模型服务暂时不可用', 'PROVIDER_UNAVAILABLE', 502));
    const { generation } = await showSettings();

    await userEvent.click(generation.getByRole('button', { name: '测试连接' }));
    expect(await screen.findByText('连接正常 · 35 ms')).toBeInTheDocument();

    await userEvent.click(generation.getByRole('button', { name: '测试连接' }));
    expect(screen.queryByText(/连接正常/)).not.toBeInTheDocument();
    expect(await screen.findByRole('alert')).toHaveTextContent('模型服务暂时不可用');
    expect(screen.queryByText(/连接正常/)).not.toBeInTheDocument();
    expect(test).toHaveBeenCalledTimes(2);
  });

  it('keeps the draft and request ID when saving fails, then allows retry', async () => {
    const save = vi.spyOn(api, 'saveModelSettings').mockRejectedValue(new ApiError('配置未保存', 'MODEL_SETTINGS_SAVE_FAILED', 503, 'settings-request'));
    const { generation, onSaved } = await showSettings();
    await userEvent.type(generation.getByLabelText('API Key'), 'draft-key');
    await userEvent.click(screen.getByRole('button', { name: '保存模型配置' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('配置未保存');
    expect(screen.getByRole('alert')).toHaveTextContent('settings-request');
    expect(generation.getByLabelText('API Key')).toHaveValue('draft-key');
    expect(onSaved).not.toHaveBeenCalled();
    expect(save).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: '保存模型配置' })).toBeEnabled();
  });

  it('offers retry when settings cannot be loaded and closes with Escape', async () => {
    vi.spyOn(api, 'modelSettings').mockRejectedValueOnce(new ApiError('连接失败')).mockResolvedValue(settings);
    const onClose = vi.fn();
    render(<ModelSettings onSaved={vi.fn()} onClose={onClose} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('连接失败');
    await userEvent.click(screen.getByRole('button', { name: '重新读取配置' }));
    expect(await screen.findByRole('group', { name: '回答生成' })).toBeInTheDocument();
    await userEvent.keyboard('{Escape}');
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('refreshes the workbench after saving and exposes its existing rebuild action', async () => {
    vi.spyOn(api, 'health')
      .mockResolvedValueOnce({ status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'ollama:old' })
      .mockResolvedValue({ status: 'needs_rebuild', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'openai:new' });
    const docs = vi.spyOn(api, 'documents').mockResolvedValue([]);
    vi.spyOn(api, 'modelSettings').mockResolvedValue(settings);
    vi.spyOn(api, 'saveModelSettings').mockResolvedValue({ ...settings, index_requires_rebuild: true });
    render(<App />);
    expect(await screen.findByText('服务已连接')).toBeInTheDocument();
    const trigger = screen.getByRole('button', { name: '模型设置' });
    await userEvent.click(trigger);
    expect(screen.getByRole('button', { name: '关闭模型设置' })).toHaveFocus();
    await screen.findByRole('group', { name: '回答生成' });
    await userEvent.click(screen.getByRole('button', { name: '保存模型配置' }));
    await waitFor(() => expect(docs).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getByRole('button', { name: '关闭模型设置' })).toBeEnabled());
    await userEvent.click(screen.getByRole('button', { name: '关闭模型设置' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
    expect(screen.getByRole('button', { name: '重建索引' })).toBeInTheDocument();
  });
});
