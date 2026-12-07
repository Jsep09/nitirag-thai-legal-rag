import { describe, expect, it } from 'vitest';
import { createSseParser, type SseEvent } from './api';

describe('createSseParser', () => {
  it('parses events split mid-event and mid-line across chunks', () => {
    const events: SseEvent[] = [];
    const p = createSseParser((e) => events.push(e));
    const full =
      'event: status\ndata: {"stage":"retrieving"}\n\n' +
      'event: result\r\ndata: {"answer":"ก"}\r\n\r\n' +
      ': keepalive\n\n' +
      'event: error\ndata: {"message":"x"}\n\n';
    for (let i = 0; i < full.length; i += 7) p.push(full.slice(i, i + 7));
    p.flush();
    expect(events).toEqual([
      { event: 'status', data: '{"stage":"retrieving"}' },
      { event: 'result', data: '{"answer":"ก"}' },
      { event: 'error', data: '{"message":"x"}' },
    ]);
  });

  it('delivers token deltas in order', () => {
    const deltas: string[] = [];
    const p = createSseParser((e) => {
      if (e.event === 'token') deltas.push((JSON.parse(e.data) as { delta: string }).delta);
    });
    const full = ['ก', 'ข', 'ค'].map((d) => `event: token\ndata: {"delta":"${d}"}\n\n`).join('');
    for (const ch of full) p.push(ch);
    expect(deltas.join('')).toBe('กขค');
  });

  it('does not emit an incomplete event until terminated', () => {
    const events: SseEvent[] = [];
    const p = createSseParser((e) => events.push(e));
    p.push('event: status\ndata: {"st');
    expect(events).toHaveLength(0);
    p.push('age":"generating"}\n\n');
    expect(events).toHaveLength(1);
  });
});
