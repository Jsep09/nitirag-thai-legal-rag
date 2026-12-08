// Types mirror docs/api-contract.md (snake_case keys kept as-is).

export type Stage = 'condensing' | 'retrieving' | 'generating';

export interface StatusPayload {
  stage: Stage;
  standalone_question?: string;
}

export interface HistoryTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface Citation {
  law: string;
  section: string;
  text: string;
}

export interface RetrievedItem {
  law: string;
  section: string;
  text: string;
  score: number;
  rank: number;
}

export interface AnswerResponse {
  answer: string;
  is_answerable: boolean;
  citations: Citation[];
  dropped_citations: string[];
  latency_ms: number;
  model: string;
  standalone_question?: string;
  language?: 'th' | 'en';
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

const BASE = ((import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '').replace(/\/+$/, '');

export interface SseEvent {
  event: string;
  data: string;
}

/** Incremental SSE parser: feed text chunks (may split anywhere), get complete events. */
export function createSseParser(onEvent: (e: SseEvent) => void) {
  let buf = '';
  const dispatch = (block: string) => {
    let event = 'message';
    const data: string[] = [];
    for (const line of block.split('\n')) {
      if (!line || line.startsWith(':')) continue;
      const i = line.indexOf(':');
      const field = i === -1 ? line : line.slice(0, i);
      let value = i === -1 ? '' : line.slice(i + 1);
      if (value.startsWith(' ')) value = value.slice(1);
      if (field === 'event') event = value;
      else if (field === 'data') data.push(value);
    }
    if (data.length) onEvent({ event, data: data.join('\n') });
  };
  return {
    push(chunk: string) {
      buf += chunk.replace(/\r\n?/g, '\n');
      let idx: number;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        dispatch(buf.slice(0, idx));
        buf = buf.slice(idx + 2);
      }
    },
    flush() {
      if (buf.trim()) dispatch(buf);
      buf = '';
    },
  };
}

async function errorFromResponse(res: Response): Promise<ApiError> {
  let msg = `เกิดข้อผิดพลาด (HTTP ${res.status})`;
  try {
    const body = (await res.json()) as { error?: string; detail?: string };
    msg = body.error ?? body.detail ?? msg;
  } catch {
    /* ignore */
  }
  return new ApiError(msg, res.status);
}

const bodyFor = (question: string, history?: HistoryTurn[]) => (history?.length ? { question, history } : { question });

export async function ask(
  question: string,
  opts: { signal?: AbortSignal; history?: HistoryTurn[] } = {},
): Promise<AnswerResponse> {
  const res = await fetch(`${BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(bodyFor(question, opts.history)),
    signal: opts.signal,
  });
  if (!res.ok) throw await errorFromResponse(res);
  return (await res.json()) as AnswerResponse;
}

export async function askStream(
  question: string,
  opts: {
    history?: HistoryTurn[];
    onStatus?: (stage: Stage, payload: StatusPayload) => void;
    onToken?: (delta: string) => void;
    onCandidates?: (items: RetrievedItem[]) => void;
    signal?: AbortSignal;
  } = {},
): Promise<AnswerResponse> {
  const res = await fetch(`${BASE}/api/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(bodyFor(question, opts.history)),
    signal: opts.signal,
  });
  if (!res.ok) throw await errorFromResponse(res);
  if (!res.body) return ask(question, { signal: opts.signal, history: opts.history }); // no streaming support: fall back

  let result: AnswerResponse | undefined;
  let failure: ApiError | undefined;
  const parser = createSseParser((e) => {
    try {
      const payload = JSON.parse(e.data);
      if (e.event === 'status') opts.onStatus?.((payload as StatusPayload).stage, payload as StatusPayload);
      else if (e.event === 'token') opts.onToken?.((payload as { delta: string }).delta);
      else if (e.event === 'citations_candidates') opts.onCandidates?.((payload as { results: RetrievedItem[] }).results);
      else if (e.event === 'result') result = payload as AnswerResponse;
      else if (e.event === 'error') failure = new ApiError((payload as { message?: string }).message ?? 'เกิดข้อผิดพลาด');
    } catch {
      /* ignore malformed event */
    }
  });

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parser.push(decoder.decode(value, { stream: true }));
  }
  parser.push(decoder.decode());
  parser.flush();

  if (failure) throw failure;
  if (!result) throw new ApiError('การเชื่อมต่อถูกตัดก่อนได้รับคำตอบ');
  return result;
}
