import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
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

  it('switches tabs with the URL hash', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('nf', { status: 404 }));
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByRole('tab', { name: 'แชท' })).toHaveAttribute('aria-selected', 'true');
    await user.click(screen.getByRole('tab', { name: 'ความแม่นยำ' }));
    expect(window.location.hash).toBe('#/accuracy');
    expect(await screen.findByText('ยังไม่มีผลการประเมิน')).toBeInTheDocument();
    window.location.hash = '#/';
    window.dispatchEvent(new HashChangeEvent('hashchange'));
    expect(await screen.findByRole('tab', { name: 'แชท', selected: true })).toBeInTheDocument();
  });
});
