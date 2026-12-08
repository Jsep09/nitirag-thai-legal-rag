import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from '../App';
import AccuracyPage from './AccuracyPage';
import sample from '../fixtures/suite.sample.json';

afterEach(() => {
  vi.restoreAllMocks();
  window.location.hash = '';
});

describe('AccuracyPage', () => {
  it('renders stat tiles and headings from the fixture', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify(sample), { status: 200 }));
    render(<AccuracyPage />);
    expect(await screen.findByText('สรุปผลโดยรวม')).toBeInTheDocument();
    expect(screen.getByText('72.0%')).toBeInTheDocument(); // hybrid hit@5
    expect(screen.getByText('62.0%')).toBeInTheDocument(); // citation f1
    expect(screen.getByText('4.0 วินาที')).toBeInTheDocument();
    expect(screen.getByText('~฿0.014')).toBeInTheDocument();
    for (const h of ['ระบบหามาตราถูกไหม', 'ยิ่งดูหลายผลลัพธ์ ยิ่งเจอครบไหม', 'คำตอบอ้างอิงมาตราถูกต้องแค่ไหน', 'เร็วแค่ไหน', 'อ่านตัวเลขยังไง'])
      expect(screen.getByRole('heading', { name: h })).toBeInTheDocument();
  });

  it('toggles a chart to a table', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify(sample), { status: 200 }));
    const user = userEvent.setup();
    render(<AccuracyPage />);
    await screen.findByText('สรุปผลโดยรวม');
    await user.click(screen.getAllByRole('switch')[0]);
    expect(screen.getByRole('table', { name: 'ความแม่นยำในการค้นหามาตรา' })).toBeInTheDocument();
  });

  it('shows empty state on 404', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('nf', { status: 404 }));
    render(<AccuracyPage />);
    expect(await screen.findByText('ยังไม่มีผลการประเมิน')).toBeInTheDocument();
  });

  it('navigates to the accuracy page via the sidebar and the URL hash', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('nf', { status: 404 }));
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByLabelText('คำถามของคุณ')).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'ความแม่นยำของระบบ' }));
    expect(window.location.hash).toBe('#/accuracy');
    expect(await screen.findByText('ยังไม่มีผลการประเมิน')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'ความแม่นยำของระบบ' })).toHaveAttribute('aria-current', 'page');
    window.location.hash = '#/';
    window.dispatchEvent(new HashChangeEvent('hashchange'));
    await waitFor(() => expect(screen.getByLabelText('คำถามของคุณ')).toBeVisible());
    expect(screen.queryByText('ยังไม่มีผลการประเมิน')).not.toBeInTheDocument();
  });

  it('opens the accuracy page directly from #/accuracy', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('nf', { status: 404 }));
    window.location.hash = '#/accuracy';
    render(<App />);
    expect(await screen.findByText('ยังไม่มีผลการประเมิน')).toBeInTheDocument();
  });
});
