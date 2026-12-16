import type { DocumentChunkPage, DocumentChunksResponse } from './api';

function count(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function nullablePage(value: unknown): boolean {
  return value === null || (count(value) && value > 0);
}

export function parseDocumentChunks(
  value: unknown, documentId: string, requestedPage: number, pageSize: number, filtered: boolean,
): DocumentChunksResponse | DocumentChunkPage {
  const data = value as DocumentChunkPage;
  if (!data || data.document_id !== documentId || typeof data.filename !== 'string'
    || typeof data.created_at !== 'string' || !count(data.size_bytes) || !count(data.chunk_count)
    || !count(data.total_chars) || !Array.isArray(data.chunks)) {
    throw new Error('Invalid document metadata');
  }

  // Only accept the legacy response when it really includes the entire document.
  const paged = ['page', 'page_size', 'matched_count', 'min_chars', 'max_chars', 'max_page']
    .some((key) => key in data);
  let start = 0;
  let expected = data.chunk_count;
  if (paged) {
    if (data.page_size !== pageSize || !count(data.matched_count) || data.matched_count > data.chunk_count
      || (!filtered && data.matched_count !== data.chunk_count) || !nullablePage(data.max_page)) {
      throw new Error('Invalid page counts');
    }
    if (data.chunk_count === 0
      ? data.min_chars !== null || data.max_chars !== null || data.total_chars !== 0 || data.max_page !== null
      : !count(data.min_chars) || !count(data.max_chars) || data.min_chars > data.max_chars) {
      throw new Error('Invalid document statistics');
    }
    const lastPage = Math.max(1, Math.ceil(data.matched_count / pageSize));
    if (data.page !== Math.min(requestedPage, lastPage)) throw new Error('Unexpected page');
    start = (data.page - 1) * pageSize;
    expected = Math.min(pageSize, data.matched_count - start);
  }
  if (data.chunks.length !== expected) throw new Error('Incomplete chunk response');
  let previous = -1;
  for (const [offset, chunk] of data.chunks.entries()) {
    if (!chunk || typeof chunk.chunk_id !== 'string' || !chunk.chunk_id || typeof chunk.text !== 'string'
      || !count(chunk.char_count) || !nullablePage(chunk.page_number) || !count(chunk.index)
      || chunk.index >= data.chunk_count || chunk.index <= previous
      || ((!paged || !filtered) && chunk.index !== start + offset)) {
      throw new Error('Invalid document chunk');
    }
    previous = chunk.index;
  }
  return data;
}
