import { afterEach, describe, expect, it, vi } from 'vitest';
import { StrictMode } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import App from './App';
import { api } from './api';
import { conversationSessionKey, loadConversationSession } from './conversationSession';

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.useRealTimers(); });

function setup(strict = false) {
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_model: 'test' });
  vi.spyOn(api, 'documents').mockResolvedValue([]);
  vi.spyOn(api, 'query').mockResolvedValue({ answer: '正常回答', sources: [] });
  return render(strict ? <StrictMode><App /></StrictMode> : <App />);
}

describe('Conversation persistence failure and lifecycle', () => {
  it('debounces typing but flushes the latest committed draft when leaving the page', async () => {
    vi.useFakeTimers();
    const setItem = vi.spyOn(Storage.prototype, 'setItem');
    const view = setup();
    const input = screen.getByRole('textbox', { name: '输入问题' });
    fireEvent.change(input, { target: { value: '草稿一' } });
    act(() => { vi.advanceTimersByTime(150); });
    fireEvent.change(input, { target: { value: '草稿二\n  保留缩进' } });
    act(() => { vi.advanceTimersByTime(299); });
    expect(setItem).not.toHaveBeenCalled();
    act(() => { vi.advanceTimersByTime(1); });
    expect(setItem).toHaveBeenCalledTimes(1);
    fireEvent.change(input, { target: { value: '离开前最后一笔' } });
    fireEvent(window, new Event('pagehide'));
    expect(loadConversationSession().snapshot.draft).toBe('离开前最后一笔');
    view.unmount();
    setItem.mockClear();
    act(() => { vi.advanceTimersByTime(1000); });
    fireEvent(window, new Event('pagehide'));
    expect(setItem).not.toHaveBeenCalled();
  });

  it('reports a quota failure, keeps the live draft usable and allows an explicit retry', async () => {
    setup();
    await screen.findByText('服务已连接');
    vi.useFakeTimers();
    const store = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new DOMException('Full', 'QuotaExceededError'); });
    const input = screen.getByRole('textbox', { name: '输入问题' });
    fireEvent.change(input, { target: { value: '保存失败也不能丢失的草稿' } });
    act(() => { vi.advanceTimersByTime(300); });
    expect(screen.getByRole('alert')).toHaveTextContent('浏览器未能保存当前会话');
    expect(input).toHaveValue('保存失败也不能丢失的草稿');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeEnabled();
    store.mockRestore();
    fireEvent.click(screen.getByRole('button', { name: '重试保存' }));
    expect(screen.queryByText(/浏览器未能保存当前会话/)).not.toBeInTheDocument();
    expect(loadConversationSession().snapshot.draft).toBe('保存失败也不能丢失的草稿');
  });

  it('starts usable and reports a blocked session storage getter without throwing', async () => {
    vi.spyOn(window, 'sessionStorage', 'get').mockImplementation(() => { throw new DOMException('Blocked', 'SecurityError'); });
    setup();
    await screen.findByText('服务已连接');
    const input = screen.getByRole('textbox', { name: '输入问题' });
    fireEvent.change(input, { target: { value: '存储不可用仍能提问' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(await screen.findByText('正常回答')).toBeInTheDocument();
    expect(screen.getByText(/浏览器未能保存当前会话/)).toBeInTheDocument();
  });

  it('discards malformed saved state with a visible notice while leaving other storage alone', async () => {
    sessionStorage.setItem(conversationSessionKey, '{broken');
    sessionStorage.setItem('unrelated-tab-state', 'keep');
    setup();
    await screen.findByText('服务已连接');
    expect(screen.getByRole('alert')).toHaveTextContent('之前保存的本页会话无法读取');
    expect(screen.queryByRole('article')).not.toBeInTheDocument();
    expect(sessionStorage.getItem('unrelated-tab-state')).toBe('keep');
    fireEvent.click(screen.getByRole('button', { name: '关闭会话保存提示' }));
    expect(screen.queryByText(/之前保存的本页会话无法读取/)).not.toBeInTheDocument();
  });

  it('reports a malformed snapshot under the same StrictMode used by the application', async () => {
    sessionStorage.setItem(conversationSessionKey, '{broken');
    setup(true);
    await screen.findByText('服务已连接');
    expect(screen.getByRole('alert')).toHaveTextContent('之前保存的本页会话无法读取');
    expect(screen.queryByRole('article')).not.toBeInTheDocument();
  });
});
