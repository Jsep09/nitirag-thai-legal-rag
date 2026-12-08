import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { detectLanguage } from './chat/language';

const sse = (...events: [string, object][]) =>
  new Response(events.map(([e, d]) => `event: ${e}\ndata: ${JSON.stringify(d)}\n\n`).join(''), { status: 200 });
const result = (extra: object = {}) => ({
  answer: 'A broker may not accept payment unless authorised (Civil and Commercial Code Section 847).',
  is_answerable: true,
  citations: [{ law: 'ประมวลกฎหมายแพ่งและพาณิชย์', section: '847', text: 'ข้อความ' }],
  dropped_citations: [],
  latency_ms: 5,
  model: 'm',
  standalone_question: 'นายหน้ามีอำนาจรับชำระหนี้แทนคู่สัญญาหรือไม่',
  language: 'en',
  ...extra,
});

afterEach(() => vi.restoreAllMocks());

describe('detectLanguage', () => {
  it('mirrors the server rule', () => {
    expect(detectLanguage('นายหน้ามีอำนาจหรือไม่')).toBe('th');
    expect(detectLanguage('Can a broker accept payment?')).toBe('en');
    expect(detectLanguage('')).toBe('en');
    expect(detectLanguage('1234 ?!')).toBe('en');
    expect(detectLanguage('ประมวลกฎหมายแพ่งและพาณิชย์ Section 1097')).toBe('th');
    expect(detectLanguage('a'.repeat(80) + 'ก'.repeat(20))).toBe('th');
    expect(detectLanguage('a'.repeat(81) + 'ก'.repeat(19))).toBe('en');
  });
});

describe('English UI', () => {
  it('welcome card has the English line and "Ask in English" chips that send immediately', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => sse(['result', result()]));
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByText('You can also ask in English — answers cite the Thai statute sections.')).toBeInTheDocument();
    expect(screen.getByText('Ask in English')).toBeInTheDocument();
    expect(screen.getByText('How many promoters does a public limited company need?')).toBeInTheDocument();
    await user.click(screen.getByText('Can a broker accept payment on behalf of a party to the contract?'));
    await screen.findByText(/A broker may not accept payment/);
    const body = JSON.parse(String((spy.mock.calls[0][1] as RequestInit).body));
    expect(body.question).toBe('Can a broker accept payment on behalf of a party to the contract?');
  });

  it('shows English status texts, the Thai-search label and English headings', async () => {
    const enc = new TextEncoder();
    let ctl!: ReadableStreamDefaultController<Uint8Array>;
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(new ReadableStream<Uint8Array>({ start: (c) => void (ctl = c) })),
    );
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('คำถามของคุณ'), 'Can a broker accept payment?{Enter}');
    expect(await screen.findByText('Understanding your question…')).toBeInTheDocument();
    ctl.enqueue(enc.encode('event: status\ndata: {"stage":"retrieving","standalone_question":"นายหน้า"}\n\n'));
    expect(await screen.findByText('Searching the law…')).toBeInTheDocument();
    ctl.enqueue(enc.encode('event: status\ndata: {"stage":"generating"}\n\n'));
    expect(await screen.findByText('Writing the answer…')).toBeInTheDocument();
    ctl.enqueue(enc.encode(`event: result\ndata: ${JSON.stringify(result({ is_answerable: false }))}\n\n`));
    ctl.close();
    expect(await screen.findByText(/Searched in Thai as: นายหน้ามีอำนาจ/)).toBeInTheDocument();
    expect(screen.getByText('Not enough information in the law corpus')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Cited sections' })).toBeInTheDocument();
    expect(screen.queryByText(/ค้นหาด้วย/)).not.toBeInTheDocument();
  });

  it('keeps Thai labels for Thai answers', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      sse(['result', result({ language: 'th', answer: 'คำตอบ' })]),
    );
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('คำถามของคุณ'), 'นายหน้า{Enter}');
    await screen.findByText('คำตอบ');
    expect(screen.getByText(/ค้นหาด้วย:/)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'มาตราที่อ้างอิง' })).toBeInTheDocument();
  });
});
