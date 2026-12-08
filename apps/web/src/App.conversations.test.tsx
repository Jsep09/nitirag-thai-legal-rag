import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { saveMessages } from './chat/model';

const result = (answer: string) => ({ answer, is_answerable: true, citations: [], dropped_citations: [], latency_ms: 5, model: 'm' });
const sse = (answer: string) => new Response(`event: result\ndata: ${JSON.stringify(result(answer))}\n\n`, { status: 200 });
const box = () => screen.getByLabelText('คำถามของคุณ');
const list = () => screen.getByRole('list', { name: 'แชทล่าสุด' });
const bodies = (f: { mock: { calls: unknown[][] } }) => f.mock.calls.map((c) => JSON.parse((c[1] as RequestInit).body as string));

afterEach(() => vi.restoreAllMocks());

async function ask(user: ReturnType<typeof userEvent.setup>, q: string, answer: string) {
  await user.type(box(), `${q}{Enter}`);
  await screen.findByText(answer);
}

describe('conversations', () => {
  it('creates a second conversation and switching back preserves messages; history is per conversation', async () => {
    const f = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementationOnce(async () => sse('ตอบ A1'))
      .mockImplementationOnce(async () => sse('ตอบ B1'))
      .mockImplementationOnce(async () => sse('ตอบ A2'));
    const user = userEvent.setup();
    render(<App />);
    await ask(user, 'คำถาม A1', 'ตอบ A1');
    await user.click(screen.getByRole('button', { name: 'แชทใหม่' }));
    expect(screen.queryByText('ตอบ A1')).not.toBeInTheDocument();
    await ask(user, 'คำถาม B1', 'ตอบ B1');

    const rows = within(list()).getAllByRole('button', { name: /^คำถาม/ });
    expect(rows.map((r) => r.textContent)).toEqual(['คำถาม B1', 'คำถาม A1']); // newest first
    expect(rows[0]).toHaveAttribute('aria-current', 'true');

    await user.click(within(list()).getByRole('button', { name: 'คำถาม A1' }));
    expect(screen.getByText('ตอบ A1')).toBeInTheDocument();
    expect(screen.queryByText('ตอบ B1')).not.toBeInTheDocument();
    await ask(user, 'ต่อ A', 'ตอบ A2');

    const b = bodies(f);
    expect(b[1]).toEqual({ question: 'คำถาม B1' }); // no history leaked from A
    expect(b[2]).toEqual({
      question: 'ต่อ A',
      history: [
        { role: 'user', content: 'คำถาม A1' },
        { role: 'assistant', content: 'ตอบ A1' },
      ],
    });
    // B is untouched
    await user.click(within(list()).getByRole('button', { name: 'คำถาม B1' }));
    expect(screen.getByText('ตอบ B1')).toBeInTheDocument();
    expect(screen.queryByText('ตอบ A2')).not.toBeInTheDocument();
  });

  it('deletes a conversation after confirmation; deleting the active one starts a fresh chat', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => sse('คำตอบ'));
    const user = userEvent.setup();
    render(<App />);
    await ask(user, 'หนึ่ง', 'คำตอบ');
    await user.click(screen.getByRole('button', { name: 'แชทใหม่' }));
    await ask(user, 'สอง', 'คำตอบ');

    await user.click(screen.getByRole('button', { name: /ตัวเลือกของแชท หนึ่ง/ }));
    await user.click(await screen.findByRole('menuitem', { name: 'ลบ' }));
    const dlg = await screen.findByRole('dialog');
    await user.click(within(dlg).getByRole('button', { name: 'ยกเลิก' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(within(list()).getByRole('button', { name: 'หนึ่ง' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /ตัวเลือกของแชท หนึ่ง/ }));
    await user.click(await screen.findByRole('menuitem', { name: 'ลบ' }));
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'ลบ' }));
    await waitFor(() => expect(within(list()).queryByRole('button', { name: 'หนึ่ง' })).not.toBeInTheDocument());
    expect(screen.getByText('คำตอบ')).toBeInTheDocument(); // active conversation "สอง" kept
    expect(JSON.parse(localStorage.getItem('nitirag.conversations.v1')!)).toHaveLength(1);

    await user.click(screen.getByRole('button', { name: /ตัวเลือกของแชท สอง/ }));
    await user.click(await screen.findByRole('menuitem', { name: 'ลบ' }));
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'ลบ' }));
    expect(await screen.findByLabelText('คำถามแนะนำ')).toBeInTheDocument();
    expect(localStorage.getItem('nitirag.conversations.v1')).toBeNull();
  });

  it('migrates the old sessionStorage chat into a conversation once', async () => {
    saveMessages([
      { id: 1, role: 'user', text: 'คำถามเก่า' },
      { id: 2, role: 'assistant', text: '', status: 'done', data: result('คำตอบเก่า') },
    ]);
    const { unmount } = render(<App />);
    expect(screen.getByText('คำตอบเก่า')).toBeInTheDocument();
    expect(within(list()).getByRole('button', { name: 'คำถามเก่า' })).toHaveAttribute('aria-current', 'true');
    expect(sessionStorage.getItem('nitirag.chat.v1')).toBeNull();
    expect(JSON.parse(localStorage.getItem('nitirag.conversations.v1')!)).toHaveLength(1);
    unmount();
    render(<App />);
    expect(within(list()).getAllByRole('button', { name: 'คำถามเก่า' })).toHaveLength(1);
  });

  it('remembers the last active conversation across reloads', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => sse('คำตอบ'));
    const user = userEvent.setup();
    const { unmount } = render(<App />);
    await ask(user, 'หนึ่ง', 'คำตอบ');
    await user.click(screen.getByRole('button', { name: 'แชทใหม่' }));
    await ask(user, 'สอง', 'คำตอบ');
    await user.click(within(list()).getByRole('button', { name: 'หนึ่ง' }));
    unmount();
    render(<App />);
    expect(within(list()).getByRole('button', { name: 'หนึ่ง' })).toHaveAttribute('aria-current', 'true');
  });

  it('switching conversation while streaming aborts the stream and keeps the partial reply as stopped', async () => {
    let signal: AbortSignal | undefined | null;
    const f = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementationOnce(async () => sse('ตอบแรก'))
      .mockImplementationOnce(async (_u, init) => {
        signal = init?.signal;
        return new Promise<Response>((_r, rej) => init?.signal?.addEventListener('abort', () => rej(new DOMException('a', 'AbortError'))));
      });
    const user = userEvent.setup();
    render(<App />);
    await ask(user, 'แรก', 'ตอบแรก');
    await user.click(screen.getByRole('button', { name: 'แชทใหม่' }));
    await user.type(box(), 'ค้าง{Enter}');
    await screen.findByRole('button', { name: 'หยุด' });
    await user.click(within(list()).getByRole('button', { name: 'แรก' }));
    expect(signal?.aborted).toBe(true);
    expect(screen.getByText('ตอบแรก')).toBeInTheDocument();
    expect(await screen.findByRole('button', { name: 'ส่ง' })).toBeInTheDocument();
    await user.click(within(list()).getByRole('button', { name: 'ค้าง' }));
    expect(screen.getByText('(หยุดแล้ว)')).toBeInTheDocument();
    expect(f).toHaveBeenCalledTimes(2);
  });

  it('"ล้างประวัติทั้งหมด" confirms and wipes storage', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => sse('คำตอบ'));
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByText('แชทเก็บไว้ในเบราว์เซอร์นี้เท่านั้น')).toBeInTheDocument();
    await ask(user, 'หนึ่ง', 'คำตอบ');
    await user.click(screen.getByRole('button', { name: 'ล้างประวัติทั้งหมด' }));
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'ล้างทั้งหมด' }));
    expect(await screen.findByLabelText('คำถามแนะนำ')).toBeInTheDocument();
    expect(localStorage.getItem('nitirag.conversations.v1')).toBeNull();
  });

  it('accuracy nav item uses the hash; GitHub link present', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', { status: 404 }));
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByRole('link', { name: 'GitHub' })).toHaveAttribute('href', 'https://github.com/Jsep09/nitirag-thai-legal-rag');
    await user.click(screen.getByRole('button', { name: 'ความแม่นยำของระบบ' }));
    expect(window.location.hash).toBe('#/accuracy');
    await user.click(screen.getByRole('button', { name: 'แชทใหม่' }));
    expect(window.location.hash).toBe('#/');
  });

  it('mobile: hamburger opens the drawer and selecting a conversation closes it', async () => {
    window.matchMedia = ((q: string) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}, dispatchEvent: () => false, onchange: null })) as unknown as typeof window.matchMedia;
    saveMessages([
      { id: 1, role: 'user', text: 'คำถามมือถือ' },
      { id: 2, role: 'assistant', text: '', status: 'done', data: result('คำตอบมือถือ') },
    ]);
    const user = userEvent.setup();
    render(<App />);
    expect(screen.queryByRole('button', { name: 'แชทใหม่' })).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'เปิดเมนู' }));
    await user.click(await screen.findByRole('button', { name: 'แชทใหม่' }));
    await waitFor(() => expect(screen.queryByRole('button', { name: 'แชทใหม่' })).not.toBeInTheDocument());
    expect(screen.getByLabelText('คำถามแนะนำ')).toBeInTheDocument();
  });
});
