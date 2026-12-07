import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';

const RESULT = {
  answer: 'ต้องมีผู้ถือหุ้นอย่างน้อยสามคน',
  is_answerable: true,
  citations: [{ law: 'ประมวลกฎหมายแพ่งและพาณิชย์', section: '1097', text: 'ข้อความมาตรา 1097' }],
  dropped_citations: ['9999'],
  latency_ms: 1234,
  model: 'gpt-4o-mini',
};

function sseResponse(parts: string[]) {
  const enc = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      parts.forEach((p) => c.enqueue(enc.encode(p)));
      c.close();
    },
  });
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

afterEach(() => vi.restoreAllMocks());

describe('App', () => {
  it('renders answer, citations, footer and dropped warning from a stream', async () => {
    const payload = `event: result\ndata: ${JSON.stringify(RESULT)}\n\n`;
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      sseResponse(['event: status\ndata: {"stage":"retrieving"}\n\nevent: sta', 'tus\ndata: {"stage":"generating"}\n\n', payload.slice(0, 20), payload.slice(20)]),
    );
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('คำถามของคุณ'), 'ถามอะไรสักอย่าง{Enter}');
    expect(await screen.findByText(RESULT.answer)).toBeInTheDocument();
    expect(screen.getByText('มาตรา 1097')).toBeInTheDocument();
    expect(screen.getByText('ข้อความมาตรา 1097')).toBeInTheDocument();
    expect(screen.getByText(/1234 ms · gpt-4o-mini/)).toBeInTheDocument();
    expect(screen.getByRole('note')).toHaveTextContent('9999');
  });

  it('accumulates tokens in order with a cursor, then swaps to final result', async () => {
    const enc = new TextEncoder();
    let ctl!: ReadableStreamDefaultController<Uint8Array>;
    const body = new ReadableStream<Uint8Array>({ start: (c) => void (ctl = c) });
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(body, { status: 200 }));
    const tok = (d: string) => enc.encode(`event: token\ndata: ${JSON.stringify({ delta: d })}\n\n`);
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('คำถามของคุณ'), 'q{Enter}');
    ctl.enqueue(tok('ต้อง'));
    ctl.enqueue(tok('มี'));
    ctl.enqueue(tok('สามคน'));
    expect(await screen.findByText(/ต้องมีสามคน/)).toBeInTheDocument();
    expect(screen.getByTestId('cursor')).toBeInTheDocument();
    ctl.enqueue(enc.encode(`event: result\ndata: ${JSON.stringify(RESULT)}\n\n`));
    ctl.close();
    expect(await screen.findByText(RESULT.answer)).toBeInTheDocument();
    expect(screen.queryByTestId('cursor')).not.toBeInTheDocument();
    expect(screen.queryByText(/ต้องมีสามคน/)).not.toBeInTheDocument();
  });

  it('stop button aborts the request', async () => {
    let signal: AbortSignal | undefined | null;
    vi.spyOn(globalThis, 'fetch').mockImplementation((_u, init) => {
      signal = init?.signal;
      return new Promise((_r, rej) => init?.signal?.addEventListener('abort', () => rej(new DOMException('a', 'AbortError'))));
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('คำถามของคุณ'), 'q{Enter}');
    await user.click(await screen.findByRole('button', { name: 'หยุด' }));
    expect(signal?.aborted).toBe(true);
    expect(await screen.findByRole('button', { name: 'ส่ง' })).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('shows error state and retries', async () => {
    const f = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(sseResponse(['event: error\ndata: {"message":"rag-core ล่ม"}\n\n']))
      .mockResolvedValueOnce(sseResponse([`event: result\ndata: ${JSON.stringify(RESULT)}\n\n`]));
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('คำถามของคุณ'), 'คำถาม{Enter}');
    expect(await screen.findByRole('alert')).toHaveTextContent('rag-core ล่ม');
    await user.click(screen.getByRole('button', { name: 'ลองอีกครั้ง' }));
    expect(await screen.findByText(RESULT.answer)).toBeInTheDocument();
    expect(f).toHaveBeenCalledTimes(2);
  });

  it('shows badge when not answerable', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      sseResponse([`event: result\ndata: ${JSON.stringify({ ...RESULT, is_answerable: false, dropped_citations: [] })}\n\n`]),
    );
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('คำถามของคุณ'), 'x{Enter}');
    expect(await screen.findByText(/ไม่พบข้อมูลเพียงพอ/)).toBeInTheDocument();
  });
});
