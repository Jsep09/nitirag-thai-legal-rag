import { describe, expect, it } from 'vitest';
import {
  buildHistory,
  capMessages,
  CONVERSATIONS_KEY,
  loadConversations,
  loadMessages,
  MAX_CONVERSATIONS,
  normalizeConversations,
  saveConversations,
  saveMessages,
  STORAGE_KEY,
  titleFromMessages,
  type ChatMessage,
  type Conversation,
} from './model';

const res = (answer: string) => ({ answer, is_answerable: true, citations: [{ law: 'x', section: '1', text: 't' }], dropped_citations: [], latency_ms: 1, model: 'm' });
function turns(n: number, qLen = 5, aLen = 5): ChatMessage[] {
  const out: ChatMessage[] = [];
  for (let i = 0; i < n; i++) {
    out.push({ id: i * 2 + 1, role: 'user', text: `q${i}`.padEnd(qLen, 'ก') });
    out.push({ id: i * 2 + 2, role: 'assistant', text: '', status: 'done', data: res(`a${i}`.padEnd(aLen, 'ข')) });
  }
  return out;
}

describe('buildHistory', () => {
  it('sends only answer text, oldest first, max 10 items', () => {
    const h = buildHistory(turns(8));
    expect(h).toHaveLength(10);
    expect(h[0]).toEqual({ role: 'user', content: 'q3กกก' });
    expect(h[1].role).toBe('assistant');
    expect(Object.keys(h[1])).toEqual(['role', 'content']);
  });
  it('excludes errored, stopped and unanswered turns', () => {
    const ms = turns(3);
    ms[3] = { ...ms[3], status: 'error', data: undefined };
    ms[5] = { ...ms[5], status: 'stopped', data: undefined, text: 'partial' };
    const h = buildHistory([...ms, { id: 99, role: 'user', text: 'pending' }]);
    expect(h.map((x) => x.content)).toEqual(['q0กกก', 'a0ขขข']);
  });
  it('truncates each item to 2000 chars', () => {
    const h = buildHistory(turns(1, 10, 5000));
    expect(h[1].content).toHaveLength(2000);
  });
  it('keeps total <= 8000 by dropping oldest exchanges first', () => {
    const h = buildHistory(turns(5, 1000, 2000)); // 3000 per exchange
    expect(h.reduce((n, x) => n + x.content.length, 0)).toBeLessThanOrEqual(8000);
    expect(h).toHaveLength(4);
    expect(h[0].content.startsWith('q3')).toBe(true);
    expect(h[0].role).toBe('user');
  });
});

describe('storage', () => {
  it('caps at 50 messages starting on a user message', () => {
    const c = capMessages(turns(30));
    expect(c.length).toBeLessThanOrEqual(50);
    expect(c[0].role).toBe('user');
  });
  it('restores and marks streaming messages stopped; survives bad JSON', () => {
    saveMessages([{ id: 1, role: 'user', text: 'a' }, { id: 2, role: 'assistant', text: 'par', status: 'streaming' }]);
    expect(loadMessages()[1].status).toBe('stopped');
    sessionStorage.setItem(STORAGE_KEY, '{bad');
    expect(loadMessages()).toEqual([]);
  });
});

describe('conversation store', () => {
  const conv = (i: number, n = 2): Conversation => ({ id: `c${i}`, title: `t${i}`, createdAt: i, updatedAt: i, messages: turns(n / 2) });
  it('caps at 30 conversations dropping the oldest, newest first; caps messages at 50', () => {
    const list = normalizeConversations([...Array(35)].map((_, i) => conv(i)).concat({ ...conv(99), messages: turns(40) }));
    expect(list).toHaveLength(MAX_CONVERSATIONS);
    expect(list[0].id).toBe('c99');
    expect(list[0].messages.length).toBeLessThanOrEqual(50);
    expect(list.some((c) => c.id === 'c0')).toBe(false);
  });
  it('round-trips through localStorage and survives bad JSON', () => {
    saveConversations([conv(1)]);
    expect(loadConversations().list.map((c) => c.id)).toEqual(['c1']);
    localStorage.setItem(CONVERSATIONS_KEY, '{bad');
    expect(loadConversations().list).toEqual([]);
  });
  it('migrates the old sessionStorage chat exactly once', () => {
    saveMessages(turns(1));
    const first = loadConversations();
    expect(first.list).toHaveLength(1);
    expect(first.migratedId).toBe(first.list[0].id);
    expect(sessionStorage.getItem(STORAGE_KEY)).toBeNull();
    const second = loadConversations();
    expect(second.list).toHaveLength(1);
    expect(second.migratedId).toBeUndefined();
  });
  it('titles are the first user question, truncated', () => {
    expect(titleFromMessages([{ id: 1, role: 'user', text: 'ก'.repeat(100) }])).toHaveLength(61);
    expect(titleFromMessages([])).toBe('แชทใหม่');
  });
});
