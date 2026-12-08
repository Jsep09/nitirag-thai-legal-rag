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

function sanitize(parsed: unknown): ChatMessage[] {
  if (!Array.isArray(parsed)) return [];
  const ok = parsed.filter(
    (m): m is ChatMessage =>
      !!m && typeof m === 'object' && typeof m.id === 'number' && (m.role === 'user' || m.role === 'assistant') && typeof m.text === 'string',
  );
  // A reply that was still streaming when the page closed can never finish.
  return capMessages(ok.map((m) => (m.status === 'streaming' ? { ...m, status: 'stopped' as const, stage: undefined } : m)));
}

/** Legacy single-chat sessionStorage loader (kept for one-time migration). */
export function loadMessages(): ChatMessage[] {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    return sanitize(JSON.parse(raw));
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

// ---- Multi-conversation store (localStorage, in-memory fallback) ----

export const CONVERSATIONS_KEY = 'nitirag.conversations.v1';
export const ACTIVE_KEY = 'nitirag.activeConversation.v1';
export const MAX_CONVERSATIONS = 30;
const TITLE_MAX = 60;

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
}

let memoryConversations: Conversation[] = [];
let memoryActive: string | null = null;

export function newConversationId(): string {
  return `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
}

export function titleFromMessages(messages: ChatMessage[]): string {
  const first = messages.find((m) => m.role === 'user')?.text.replace(/\s+/g, ' ').trim() ?? '';
  if (!first) return 'แชทใหม่';
  return first.length > TITLE_MAX ? `${first.slice(0, TITLE_MAX)}…` : first;
}

/** Newest first, capped to MAX_CONVERSATIONS (oldest dropped), messages capped. */
export function normalizeConversations(list: Conversation[]): Conversation[] {
  return [...list]
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, MAX_CONVERSATIONS)
    .map((c) => ({ ...c, messages: capMessages(c.messages) }));
}

function parseConversations(raw: string): Conversation[] {
  const parsed: unknown = JSON.parse(raw);
  if (!Array.isArray(parsed)) return [];
  const out: Conversation[] = [];
  for (const c of parsed) {
    if (!c || typeof c !== 'object' || typeof c.id !== 'string') continue;
    const messages = sanitize(c.messages);
    if (messages.length === 0) continue;
    out.push({
      id: c.id,
      title: typeof c.title === 'string' && c.title ? c.title : titleFromMessages(messages),
      createdAt: typeof c.createdAt === 'number' ? c.createdAt : Date.now(),
      updatedAt: typeof c.updatedAt === 'number' ? c.updatedAt : Date.now(),
      messages,
    });
  }
  return normalizeConversations(out);
}

export function saveConversations(list: Conversation[]): void {
  memoryConversations = list;
  try {
    if (list.length === 0) localStorage.removeItem(CONVERSATIONS_KEY);
    else localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(list));
  } catch {
    /* storage unavailable or full: keep working in memory */
  }
}

/** Loads conversations; migrates a legacy sessionStorage chat once. */
export function loadConversations(): { list: Conversation[]; migratedId?: string } {
  let list: Conversation[];
  try {
    const raw = localStorage.getItem(CONVERSATIONS_KEY);
    try {
      list = raw ? parseConversations(raw) : [];
    } catch {
      list = []; // corrupt data
    }
  } catch {
    list = memoryConversations; // storage unavailable
  }
  let migratedId: string | undefined;
  const legacy = loadMessages();
  if (legacy.length > 0) {
    const now = Date.now();
    const conv: Conversation = { id: newConversationId(), title: titleFromMessages(legacy), createdAt: now, updatedAt: now, messages: legacy };
    list = normalizeConversations([conv, ...list]);
    migratedId = conv.id;
    saveConversations(list);
  }
  try {
    sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
  return { list, migratedId };
}

export function loadActiveId(): string | null {
  try {
    return localStorage.getItem(ACTIVE_KEY);
  } catch {
    return memoryActive;
  }
}

export function saveActiveId(id: string | null): void {
  memoryActive = id;
  try {
    if (id) localStorage.setItem(ACTIVE_KEY, id);
    else localStorage.removeItem(ACTIVE_KEY);
  } catch {
    /* ignore */
  }
}
