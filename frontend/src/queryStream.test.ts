import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, registerQueryStream } from './api';

afterEach(() => vi.restoreAllMocks());

function streamResponse(body: ReadableStream<Uint8Array>) {
  return new Response(body, {
    headers: { 'Content-Type': 'text/event-stream', 'X-Request-ID': 'stream-request' },
  });
}

describe('streaming query transport', () => {
  it('joins SSE data lines and decodes UTF-8 across network chunks', async () => {
    const encoder = new TextEncoder();
    const bytes = encoder.encode([
      ': heartbeat\r\n',
      'data: {"type":"delta",\r\n',
      'data: "text":"中文回答"}\r\n\r\n',
      'data: {"type":"done","answer":"中文回答","sources":[]}\r\n\r\n',
    ].join(''));
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamResponse(new ReadableStream({
      start(controller) {
        for (const byte of bytes) controller.enqueue(new Uint8Array([byte]));
        controller.close();
      },
    })));
    const controller = new AbortController();
    const onDelta = vi.fn();
    registerQueryStream(controller.signal, { onDelta });

    await expect(api.query('question', undefined, controller.signal)).resolves.toMatchObject({ answer: '中文回答' });
    expect(onDelta).toHaveBeenCalledOnce();
    expect(onDelta).toHaveBeenCalledWith('中文回答');
  });

  it('finishes at the done event without requiring the connection to close', async () => {
    let reads = 0;
    const cancel = vi.fn();
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamResponse(new ReadableStream({
      pull(controller) {
        if (reads++ === 0) {
          controller.enqueue(new TextEncoder().encode('data: {"type":"done","answer":"complete","sources":[]}\n\n'));
        } else {
          controller.error(new Error('connection failed after the answer completed'));
        }
      },
      cancel,
    }, { highWaterMark: 0 })));

    await expect(api.query('question')).resolves.toMatchObject({ answer: 'complete' });
    expect(reads).toBe(1);
    expect(cancel).toHaveBeenCalledOnce();
  });

  it('rejects an interrupted stream that has no done event', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamResponse(new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('data: {"type":"delta","text":"partial"}\n\n'));
        controller.close();
      },
    })));
    await expect(api.query('question')).rejects.toMatchObject({ code: 'HTTP_ERROR', requestId: 'stream-request' });
  });

  it('does not accept a done payload from an incomplete SSE frame', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamResponse(new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('data: {"type":"done","answer":"partial","sources":[]}\n'));
        controller.close();
      },
    })));
    await expect(api.query('question')).rejects.toMatchObject({ code: 'HTTP_ERROR', requestId: 'stream-request' });
  });
});
