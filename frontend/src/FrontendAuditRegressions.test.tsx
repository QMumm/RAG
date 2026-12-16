import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, type DocumentChunksResponse, type DocumentRecord } from './api';
import { DocumentChunksModal } from './DocumentChunksModal';
import { saveConversationSession } from './conversationSession';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const documentRecord: DocumentRecord = {
  document_id: 'notes', filename: 'notes.md', size_bytes: 80,
  chunk_count: 1, created_at: '2026-12-10T00:00:00Z',
};

function chunkResponse(text: string): DocumentChunksResponse {
  return {
    ...documentRecord, total_chars: text.length,
    chunks: [{ chunk_id: 'c1', index: 0, text, page_number: null, char_count: text.length }],
  };
}

describe('Frontend audit regressions', () => {
  it('highlights the original matching text after a Unicode case mapping changes length', async () => {
    vi.spyOn(api, 'documentChunks').mockResolvedValue(chunkResponse('İABC: a+b [1]'));
    const { container } = render(<DocumentChunksModal document={documentRecord} onClose={vi.fn()} />);
    await screen.findByText('İABC: a+b [1]');

    fireEvent.change(screen.getByRole('searchbox', { name: '筛选文档片段' }), { target: { value: 'a' } });
    expect([...container.querySelectorAll('mark')].map((mark) => mark.textContent)).toEqual(['A', 'a']);
    expect(container.querySelector('.chunk-item-text')).toHaveTextContent('İABC: a+b [1]');

    fireEvent.change(screen.getByRole('searchbox', { name: '筛选文档片段' }), { target: { value: 'a+b [1]' } });
    expect(container.querySelector('mark')).toHaveTextContent('a+b [1]');
  });

  it('restores every supported per-entry topK when editing a restored question', async () => {
    expect(saveConversationSession({
      chat: [{
        id: 'restored', question: '恢复的问题', result: null, status: 'stopped',
        createdAt: documentRecord.created_at, scope: '全部资料', topK: 20,
      }],
      draft: '', selectedDocumentIds: [], inspectedEntryId: null,
    })).toBe(true);
    vi.spyOn(api, 'documents').mockResolvedValue([documentRecord]);
    vi.spyOn(api, 'health').mockResolvedValue({
      status: 'ok', documents: 1, chunks: 1, indexed_vectors: 1, embedding_model: 'test',
    });
    const query = vi.spyOn(api, 'query').mockResolvedValue({ answer: '已使用原参数', sources: [] });
    render(<App />);
    await screen.findByText('服务已连接');

    await userEvent.click(screen.getByRole('button', { name: '修改问题' }));
    expect(screen.getByRole('combobox', { name: '检索片段数' })).toHaveValue('20');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));
    await screen.findByText('已使用原参数');
    expect(query.mock.calls[0][4]).toBe(20);
  });
});
