import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { api, type ModelConfiguration } from './api';
import { ModelSettings } from './ModelSettings';

const settings: ModelConfiguration = {
  generation: { provider: 'ollama', base_url: 'http://localhost:11434', model: 'qwen2.5:3b', api_key_configured: false },
  embedding: { provider: 'fastembed', base_url: '', model: 'BAAI/bge-small-zh-v1.5', api_key_configured: false },
  rerank: { provider: 'none', base_url: 'https://api.cohere.com/v2', model: 'BAAI/bge-reranker-base', api_key_configured: false },
  index_requires_rebuild: false,
};

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

async function showSettings(configuration = settings) {
  vi.spyOn(api, 'modelSettings').mockResolvedValue(configuration);
  render(<ModelSettings onSaved={vi.fn()} onClose={vi.fn()} />);
  await screen.findByRole('group', { name: '回答生成' });
  return {
    generation: within(screen.getByRole('group', { name: '回答生成' })),
    embedding: within(screen.getByRole('group', { name: '向量模型' })),
    rerank: within(screen.getByRole('group', { name: '候选重排' })),
  };
}

describe('Model protocol switching', () => {
  it.each([
    ['ollama', 'http://127.0.0.1:11434', 'bge-m3'],
    ['openai', 'https://api.openai.com/v1', 'text-embedding-3-small'],
  ])('supplies an embedding endpoint and task-specific model after FastEmbed changes to %s', async (provider, baseUrl, model) => {
    const test = vi.spyOn(api, 'testModelConnection').mockResolvedValue({ status: 'ok', target: 'embedding', duration_ms: 5 });
    const { embedding } = await showSettings();
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: provider } });
    expect(embedding.getByLabelText('服务地址')).toHaveValue(baseUrl);
    expect(embedding.getByLabelText('模型名称')).toHaveValue(model);
    await userEvent.click(embedding.getByRole('button', { name: '测试连接' }));
    expect(test).toHaveBeenCalledWith(expect.objectContaining({
      embedding: expect.objectContaining({ provider, base_url: baseUrl, model, api_key: null }),
    }), 'embedding');
  });

  it('preserves custom remote embedding configuration across a local-model detour without restoring typed credentials', async () => {
    vi.spyOn(api, 'listModels').mockResolvedValue({ target: 'embedding', models: [{ id: 'custom-vector' }], truncated: false });
    vi.spyOn(api, 'testModelConnection').mockResolvedValue({ status: 'ok', target: 'embedding', duration_ms: 8 });
    const { embedding } = await showSettings({
      ...settings,
      embedding: { provider: 'openai', base_url: 'http://127.0.0.1:1234/v1', model: 'custom-vector', api_key_configured: true },
    });
    await userEvent.click(embedding.getByRole('button', { name: '获取模型列表' }));
    expect(await embedding.findByLabelText('可用模型')).toBeInTheDocument();
    await userEvent.click(embedding.getByRole('button', { name: '测试连接' }));
    expect(await embedding.findByText(/连接正常/)).toBeInTheDocument();
    fireEvent.change(embedding.getByLabelText('API Key'), { target: { value: 'unsaved-secret' } });
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'fastembed' } });
    expect(embedding.getByLabelText('模型名称')).toHaveValue('BAAI/bge-small-zh-v1.5');
    expect(embedding.queryByLabelText('服务地址')).not.toBeInTheDocument();
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'openai' } });
    expect(embedding.getByLabelText('服务地址')).toHaveValue('http://127.0.0.1:1234/v1');
    expect(embedding.getByLabelText('模型名称')).toHaveValue('custom-vector');
    expect(embedding.getByLabelText('API Key')).toHaveValue('');
    expect(embedding.getByLabelText('API Key')).toHaveAttribute('placeholder', '已配置，留空保留');
    expect(embedding.queryByLabelText('可用模型')).not.toBeInTheDocument();
    expect(embedding.queryByText(/连接正常/)).not.toBeInTheDocument();
  });

  it('discards previous protocol drafts after saving the server configuration', async () => {
    const save = vi.spyOn(api, 'saveModelSettings').mockResolvedValue(settings);
    const { embedding } = await showSettings();
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'openai' } });
    fireEvent.change(embedding.getByLabelText('服务地址'), { target: { value: 'https://old-draft.test/v1' } });
    fireEvent.change(embedding.getByLabelText('模型名称'), { target: { value: 'old-draft-vector' } });
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'fastembed' } });
    await userEvent.click(screen.getByRole('button', { name: '保存模型配置' }));
    expect(await screen.findByText('模型配置已保存并生效。')).toBeInTheDocument();
    expect(save).toHaveBeenCalledWith(expect.objectContaining({ embedding: expect.objectContaining({ provider: 'fastembed' }) }));
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'openai' } });
    expect(embedding.getByLabelText('服务地址')).toHaveValue('https://api.openai.com/v1');
    expect(embedding.getByLabelText('模型名称')).toHaveValue('text-embedding-3-small');
  });

  it('switches default HTTP embeddings by task and keeps custom HTTP gateways and models', async () => {
    const { embedding } = await showSettings({
      ...settings,
      embedding: { provider: 'ollama', base_url: 'http://localhost:11434/', model: 'bge-m3', api_key_configured: false },
    });
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'openai' } });
    expect(embedding.getByLabelText('服务地址')).toHaveValue('https://api.openai.com/v1');
    expect(embedding.getByLabelText('模型名称')).toHaveValue('text-embedding-3-small');
    fireEvent.change(embedding.getByLabelText('服务地址'), { target: { value: 'https://gateway.test/v1' } });
    fireEvent.change(embedding.getByLabelText('模型名称'), { target: { value: 'gateway-vector' } });
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'fastembed' } });
    fireEvent.change(embedding.getByLabelText('服务类型'), { target: { value: 'openai' } });
    expect(embedding.getByLabelText('服务地址')).toHaveValue('https://gateway.test/v1');
    expect(embedding.getByLabelText('模型名称')).toHaveValue('gateway-vector');
  });

  it('uses Cohere and CrossEncoder models for their own protocols and restores the configured remote draft', async () => {
    const test = vi.spyOn(api, 'testModelConnection').mockResolvedValue({ status: 'ok', target: 'rerank', duration_ms: 5 });
    const { rerank } = await showSettings();
    fireEvent.change(rerank.getByLabelText('服务类型'), { target: { value: 'cohere' } });
    expect(rerank.getByLabelText('服务地址')).toHaveValue('https://api.cohere.com/v2');
    expect(rerank.getByLabelText('模型名称')).toHaveValue('rerank-v3.5');
    fireEvent.change(rerank.getByLabelText('服务地址'), { target: { value: 'https://rerank.test/v2' } });
    fireEvent.change(rerank.getByLabelText('模型名称'), { target: { value: 'custom-reranker' } });
    fireEvent.change(rerank.getByLabelText('API Key'), { target: { value: 'cohere-draft-secret' } });
    fireEvent.change(rerank.getByLabelText('服务类型'), { target: { value: 'cross_encoder' } });
    expect(rerank.queryByLabelText('服务地址')).not.toBeInTheDocument();
    expect(rerank.queryByLabelText('API Key')).not.toBeInTheDocument();
    expect(rerank.getByLabelText('模型名称')).toHaveValue('BAAI/bge-reranker-base');
    await userEvent.click(rerank.getByRole('button', { name: '测试连接' }));
    expect(test).toHaveBeenCalledWith(expect.objectContaining({ rerank: expect.objectContaining({ provider: 'cross_encoder', model: 'BAAI/bge-reranker-base', api_key: null }) }), 'rerank');
    fireEvent.change(rerank.getByLabelText('服务类型'), { target: { value: 'none' } });
    expect(rerank.queryByLabelText('模型名称')).not.toBeInTheDocument();
    fireEvent.change(rerank.getByLabelText('服务类型'), { target: { value: 'cohere' } });
    expect(rerank.getByLabelText('服务地址')).toHaveValue('https://rerank.test/v2');
    expect(rerank.getByLabelText('模型名称')).toHaveValue('custom-reranker');
    expect(rerank.getByLabelText('API Key')).toHaveValue('');
  });

  it('keeps a custom local reranker separate from a first-time Cohere configuration', async () => {
    const { rerank } = await showSettings({
      ...settings,
      rerank: { provider: 'cross_encoder', base_url: 'https://api.cohere.com/v2', model: 'D:/models/local-reranker', api_key_configured: false },
    });
    fireEvent.change(rerank.getByLabelText('服务类型'), { target: { value: 'cohere' } });
    expect(rerank.getByLabelText('模型名称')).toHaveValue('rerank-v3.5');
    fireEvent.change(rerank.getByLabelText('服务类型'), { target: { value: 'cross_encoder' } });
    expect(rerank.getByLabelText('模型名称')).toHaveValue('D:/models/local-reranker');
  });
});
