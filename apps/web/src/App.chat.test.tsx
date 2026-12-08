import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { saveMessages } from './chat/model';

const result = (answer: string, extra: object = {}) => ({
  answer,
  is_answerable: true,
  citations: [],
  dropped_citations: [],
  latency_ms: 5,
  model: 'm',
  ...extra,
});
const sse = (...events: [string, object][]) =>
  new Response(events.map(([e, d]) => `event: ${e}\ndata: ${JSON.stringify(d)}\n\n`).join(''), { status: 200 });

afterEach(() => vi.restoreAllMocks());

const box = () => screen.getByLabelText('คำถามของคุณ');
const bodies = (f: { mock: { calls: unknown[][] } }) => f.mock.calls.map((c) => JSON.parse((c[1] as RequestInit).body as string));

describe('multi-turn chat', () => {
  it('sends first Q/A as history on the second request and shows standalone question only when different', async () => {
    const f = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementationOnce(async () => sse(['result', result('คำตอบแรก', { standalone_question: 'คำถามแรก' })]))
      .mockImplementationOnce(async () =>
        sse(
          ['status', { stage: 'condensing' }],
          ['status', { stage: 'retrieving', standalone_question: 'คำถามเต็ม' }],
          ['result', result('คำตอบสอง', { standalone_question: 'คำถามเต็ม' })],
        ),
      );
    const user = userEvent.setup();
    render(<App />);
    await user.type(box(), 'คำถามแรก{Enter}');
    expect(await screen.findByText('คำตอบแรก')).toBeInTheDocument();
    expect(screen.queryByText(/ค้นหาด้วย/)).not.toBeInTheDocument();
    await user.type(box(), 'แล้วล่ะ{Enter}');
    expect(await screen.findByText('คำตอบสอง')).toBeInTheDocument();
    const [b1, b2] = bodies(f);
    expect(b1).toEqual({ question: 'คำถามแรก' });
    expect(b2).toEqual({
      question: 'แล้วล่ะ',
      history: [
        { role: 'user', content: 'คำถามแรก' },
        { role: 'assistant', content: 'คำตอบแรก' },
      ],
    });
    expect(screen.getByText(/ค้นหาด้วย: คำถามเต็ม/)).toBeInTheDocument();
  });

  it('shows condensing status text', async () => {
    const enc = new TextEncoder();
    let ctl!: ReadableStreamDefaultController<Uint8Array>;
    saveMessages([
      { id: 1, role: 'user', text: 'ก' },
      { id: 2, role: 'assistant', text: '', status: 'done', data: result('ข') },
    ]);
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(new ReadableStream<Uint8Array>({ start: (c) => void (ctl = c) })));
    const user = userEvent.setup();
    render(<App />);
    await user.type(box(), 'ต่อ{Enter}');
    expect(await screen.findByText('กำลังทำความเข้าใจคำถามต่อเนื่อง…')).toBeInTheDocument();
    ctl.enqueue(enc.encode('event: status\ndata: {"stage":"retrieving"}\n\n'));
    expect(await screen.findByText('กำลังค้นหามาตรา…')).toBeInTheDocument();
    ctl.close();
  });

  it('does not send errored turns in history', async () => {
    const f = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementationOnce(async () => sse(['error', { message: 'พัง' }]))
      .mockImplementationOnce(async () => sse(['result', result('ok')]));
    const user = userEvent.setup();
    render(<App />);
    await user.type(box(), 'หนึ่ง{Enter}');
    expect(await screen.findByRole('alert')).toHaveTextContent('พัง');
    await user.type(box(), 'สอง{Enter}');
    await screen.findByText('ok');
    expect(bodies(f)[1]).toEqual({ question: 'สอง' });
  });

  it('stop keeps partial text marked (หยุดแล้ว)', async () => {
    const enc = new TextEncoder();
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_u, init) => {
      const body = new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(enc.encode('event: token\ndata: {"delta":"บางส่วน"}\n\n'));
          init?.signal?.addEventListener('abort', () => c.error(new DOMException('a', 'AbortError')));
        },
      });
      return new Response(body);
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(box(), 'q{Enter}');
    await screen.findByText(/บางส่วน/);
    await user.click(screen.getByRole('button', { name: 'หยุด' }));
    expect(await screen.findByText('(หยุดแล้ว)')).toBeInTheDocument();
    expect(screen.getByText(/บางส่วน/)).toBeInTheDocument();
  });

  it('"แชทใหม่" starts an empty chat without a dialog and keeps the old one in the sidebar', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => sse(['result', result('คำตอบ')]));
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole('button', { name: 'แชทใหม่' })); // empty: nothing happens
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(localStorage.getItem('nitirag.conversations.v1')).toBeNull(); // not persisted before first message
    await user.type(box(), 'q{Enter}');
    await screen.findByText('คำตอบ');
    expect(localStorage.getItem('nitirag.conversations.v1')).toContain('คำตอบ');
    await user.click(screen.getByRole('button', { name: 'แชทใหม่' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.queryByText('คำตอบ')).not.toBeInTheDocument();
    expect(screen.getByLabelText('คำถามแนะนำ')).toBeInTheDocument();
    expect(within(screen.getByRole('list', { name: 'แชทล่าสุด' })).getByRole('button', { name: 'q' })).toBeInTheDocument();
  });

  it('shows the char counter only above 800 characters', async () => {
    const user = userEvent.setup();
    render(<App />);
    fireEvent.change(box(), { target: { value: 'ก'.repeat(800) } });
    expect(screen.queryByText('800/1000')).not.toBeInTheDocument();
    fireEvent.change(box(), { target: { value: 'ก'.repeat(801) } });
    expect(screen.getByText('801/1000')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'ส่ง' })).toBeEnabled();
    fireEvent.change(box(), { target: { value: 'ก'.repeat(1001) } });
    expect(screen.getByRole('button', { name: 'ส่ง' })).toBeDisabled();
    void user;
  });

  it('welcome card explains the bot and a suggestion sends immediately', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => sse(['result', result('ตอบแล้ว')]));
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByRole('heading', { name: 'ผู้ช่วยตอบคำถามกฎหมายธุรกิจไทย' })).toBeInTheDocument();
    expect(box()).not.toHaveAttribute('placeholder');
    await user.click(screen.getByText('นายหน้ามีอำนาจรับชำระหนี้แทนคู่สัญญาหรือไม่'));
    await screen.findByText('ตอบแล้ว');
    const body = JSON.parse(String((spy.mock.calls[0][1] as RequestInit).body));
    expect(body.question).toBe('นายหน้ามีอำนาจรับชำระหนี้แทนคู่สัญญาหรือไม่');
    expect(screen.queryByLabelText('คำถามแนะนำ')).not.toBeInTheDocument();
  });

  it('restores the conversation from the old sessionStorage chat', () => {
    saveMessages([
      { id: 1, role: 'user', text: 'คำถามเก่า' },
      { id: 2, role: 'assistant', text: '', status: 'done', data: result('คำตอบเก่า') },
    ]);
    render(<App />);
    const log = within(screen.getByRole('log'));
    expect(log.getByText('คำถามเก่า')).toBeInTheDocument();
    expect(log.getByText('คำตอบเก่า')).toBeInTheDocument();
  });
});
