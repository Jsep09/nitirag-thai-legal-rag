import type { AnswerResponse, HistoryTurn, Stage } from '../api';

export const MAX_MESSAGES = 50;
export const HISTORY_MAX_ITEMS = 10;
export const HISTORY_MAX_ITEM_CHARS = 2000;
export const HISTORY_MAX_TOTAL_CHARS = 8000;
export const STORAGE_KEY = 'nitirag.chat.v1';

export type AssistantStatus = 'streaming' | 'done' | 'error' | 'stopped';

export interface ChatMessage {
  id: number;
  role: 'user' | 'assistant';
  /** User text, or the assistant's streamed/final answer text. */
  text: string;
  status?: AssistantStatus;
  stage?: Stage;
  standalone?: string;
  data?: AnswerResponse;
  error?: string;
}

/**
 * History for the API: last completed (user, assistant-done) exchanges, final answer text only.
 * At most 10 items, each <= 2000 chars, total <= 8000 chars; oldest exchanges are dropped first.
 */
export function buildHistory(messages: ChatMessage[]): HistoryTurn[] {
  const pairs: HistoryTurn[][] = [];
  for (let i = 0; i + 1 < messages.length; i++) {
    const u = messages[i];
    const a = messages[i + 1];
    if (u.role !== 'user' || a.role !== 'assistant' || a.status !== 'done' || !a.data) continue;
    const q = u.text.slice(0, HISTORY_MAX_ITEM_CHARS);
    const ans = a.data.answer.slice(0, HISTORY_MAX_ITEM_CHARS);
    if (!q.trim() || !ans.trim()) continue;
    pairs.push([
      { role: 'user', content: q },
      { role: 'assistant', content: ans },
    ]);
    i++;
  }
  let kept = pairs.slice(-Math.floor(HISTORY_MAX_ITEMS / 2));
  const size = (ps: HistoryTurn[][]) => ps.reduce((n, p) => n + p[0].content.length + p[1].content.length, 0);
  while (kept.length && size(kept) > HISTORY_MAX_TOTAL_CHARS) kept = kept.slice(1);
  return kept.flat();
}

export function capMessages(messages: ChatMessage[]): ChatMessage[] {
  if (messages.length <= MAX_MESSAGES) return messages;
  let out = messages.slice(-MAX_MESSAGES);
  while (out.length && out[0].role !== 'user') out = out.slice(1);
  return out;
}

export function loadMessages(): ChatMessage[] {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const ok = parsed.filter(
      (m): m is ChatMessage =>
        !!m && typeof m === 'object' && typeof m.id === 'number' && (m.role === 'user' || m.role === 'assistant') && typeof m.text === 'string',
    );
    // A reply that was still streaming when the page closed can never finish.
    return capMessages(ok.map((m) => (m.status === 'streaming' ? { ...m, status: 'stopped' as const, stage: undefined } : m)));
  } catch {
    return [];
  }
}

export function saveMessages(messages: ChatMessage[]): void {
  try {
    if (messages.length === 0) sessionStorage.removeItem(STORAGE_KEY);
    else sessionStorage.setItem(STORAGE_KEY, JSON.stringify(capMessages(messages)));
  } catch {
    /* storage unavailable or full: keep working in memory */
  }
}
