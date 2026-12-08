import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import {
  Box,
  Chip,
  Drawer,
  Fab,
  IconButton,
  InputBase,
  Paper,
  Stack,
  Typography,
  useMediaQuery,
  useTheme,
} from '@mui/material';
import SendIcon from '@mui/icons-material/ArrowUpward';
import StopIcon from '@mui/icons-material/Stop';
import GavelIcon from '@mui/icons-material/Gavel';
import MenuIcon from '@mui/icons-material/Menu';
import { askStream } from './api';
import { detectLanguage } from './chat/language';
import { AssistantBubble, UserBubble } from './components/MessageBubble';
import SidebarContent, { SIDEBAR_WIDTH } from './components/Sidebar';
import {
  buildHistory,
  capMessages,
  loadActiveId,
  loadConversations,
  newConversationId,
  normalizeConversations,
  saveActiveId,
  saveConversations,
  titleFromMessages,
  type ChatMessage,
  type Conversation,
} from './chat/model';

const AccuracyPage = lazy(() => import('./pages/AccuracyPage'));
const pageFromHash = () => (window.location.hash.startsWith('#/accuracy') ? 'accuracy' : 'chat');

const MAX = 1000;
const COUNTER_FROM = 800;
const COLUMN_SX = { maxWidth: 768, width: '100%', mx: 'auto', px: { xs: 2, sm: 3 } } as const;

// Suggested starters, grouped by topic. Clicking one sends it straight away.
const SUGGESTIONS: { topic: string; questions: string[] }[] = [
  {
    topic: 'ห้างหุ้นส่วน',
    questions: [
      'หุ้นส่วนผู้จัดการในห้างหุ้นส่วนจำกัดต้องรับผิดในหนี้ของห้างอย่างไร',
      'หุ้นส่วนจำพวกจำกัดความรับผิดเอาชื่อตัวเองไประคนเป็นชื่อห้างได้ไหม',
    ],
  },
  {
    topic: 'บริษัท',
    questions: [
      'ผู้ถือหุ้นบริษัทจำกัดต้องรับผิดในหนี้ของบริษัทแค่ไหน',
      'บริษัทมหาชนจำกัดต้องมีผู้เริ่มจัดตั้งอย่างน้อยกี่คน',
    ],
  },
  {
    topic: 'สัญญาและนายหน้า',
    questions: [
      'นายหน้ามีอำนาจรับชำระหนี้แทนคู่สัญญาหรือไม่',
      'นายหน้าจะได้ค่าบำเหน็จเมื่อไร',
    ],
  },
  {
    topic: 'Ask in English',
    questions: [
      'Can a broker accept payment on behalf of a party to the contract?',
      'How many promoters does a public limited company need?',
    ],
  },
];

function initState() {
  const { list, migratedId } = loadConversations();
  const saved = loadActiveId();
  const id = migratedId ?? (saved && list.some((c) => c.id === saved) ? saved : null);
  const conv = id ? list.find((c) => c.id === id) : undefined;
  return { list, activeId: conv?.id ?? newConversationId(), messages: conv?.messages ?? [] };
}

export default function App() {
  const theme = useTheme();
  const isDesktop = useMediaQuery(theme.breakpoints.up('md'), { noSsr: true });
  const [drawerOpen, setDrawerOpen] = useState(false);

  const [page, setPage] = useState<'chat' | 'accuracy'>(pageFromHash);
  useEffect(() => {
    const on = () => setPage(pageFromHash());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);

  const init = useMemo(initState, []);
  const [conversations, setConversations] = useState<Conversation[]>(init.list);
  const [activeId, setActiveIdState] = useState(init.activeId);
  const activeIdRef = useRef(init.activeId);
  const [messages, setMessagesState] = useState<ChatMessage[]>(init.messages);
  const messagesRef = useRef(messages);
  const dirtyRef = useRef(false);

  const setActiveId = useCallback((id: string) => {
    activeIdRef.current = id;
    setActiveIdState(id);
  }, []);
  const setMessages = useCallback((fn: (m: ChatMessage[]) => ChatMessage[]) => {
    messagesRef.current = fn(messagesRef.current);
    dirtyRef.current = true;
    setMessagesState(messagesRef.current);
  }, []);
  const patch = useCallback(
    (id: number, p: Partial<ChatMessage>) =>
      setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...p } : m))),
    [setMessages],
  );

  const conversationsRef = useRef(conversations);
  const applyConversations = useCallback((list: Conversation[]) => {
    conversationsRef.current = list;
    setConversations(list);
    saveConversations(list);
  }, []);
  /** Writes (or removes, when empty) one conversation in the store. */
  const commit = useCallback(
    (id: string, msgs: ChatMessage[]) => {
      const rest = conversationsRef.current.filter((c) => c.id !== id);
      if (msgs.length === 0) return applyConversations(rest);
      const prev = conversationsRef.current.find((c) => c.id === id);
      const now = Date.now();
      const conv: Conversation = {
        id,
        title: titleFromMessages(msgs),
        createdAt: prev?.createdAt ?? now,
        updatedAt: now,
        messages: capMessages(msgs),
      };
      applyConversations(normalizeConversations([conv, ...rest]));
    },
    [applyConversations],
  );

  const [question, setQuestion] = useState('');
  const [showJump, setShowJump] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const idRef = useRef(messages.reduce((n, m) => Math.max(n, m.id), 0));
  const threadRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);

  const loading = messages.some((m) => m.status === 'streaming');
  const tooLong = question.length > MAX;

  useEffect(() => saveActiveId(activeId), [activeId]);

  // Persist after real changes (never while a reply is mid-stream: partial text is not kept).
  useEffect(() => {
    if (loading || !dirtyRef.current) return;
    dirtyRef.current = false;
    commit(activeIdRef.current, messages);
  }, [messages, loading, commit]);

  // Auto-scroll to the newest content unless the user scrolled up.
  useEffect(() => {
    const el = threadRef.current;
    if (!el) return;
    if (stickRef.current) el.scrollTop = el.scrollHeight;
    else if (loading) setShowJump(true);
  }, [messages, loading, page]);

  function onThreadScroll() {
    const el = threadRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    stickRef.current = atBottom;
    if (atBottom) setShowJump(false);
  }

  function jumpToBottom() {
    const el = threadRef.current;
    stickRef.current = true;
    setShowJump(false);
    if (el) el.scrollTop = el.scrollHeight;
  }

  async function run(assistantId: number, q: string, history: ReturnType<typeof buildHistory>) {
    const convId = activeIdRef.current;
    // After switching/deleting a conversation, late events of the old stream must not touch the new one.
    const live = () => activeIdRef.current === convId;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    patch(assistantId, {
      status: 'streaming',
      stage: history.length || detectLanguage(q) === 'en' ? 'condensing' : 'retrieving',
      text: '',
      data: undefined,
      error: undefined,
      standalone: undefined,
    });
    try {
      const data = await askStream(q, {
        history,
        signal: ctrl.signal,
        onStatus: (stage, p) => {
          if (live()) patch(assistantId, p.standalone_question ? { stage, standalone: p.standalone_question } : { stage });
        },
        onToken: (d) => {
          if (live()) setMessages((ms) => ms.map((m) => (m.id === assistantId ? { ...m, text: m.text + d } : m)));
        },
      });
      if (live()) patch(assistantId, { status: 'done', stage: undefined, data, text: data.answer });
    } catch (e) {
      if (!live()) return;
      if (ctrl.signal.aborted) patch(assistantId, { status: 'stopped', stage: undefined });
      else
        patch(assistantId, {
          status: 'error',
          stage: undefined,
          error: e instanceof Error ? e.message : 'เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ',
        });
    } finally {
      if (abortRef.current === ctrl) abortRef.current = null;
    }
  }

  function submit(raw: string) {
    const q = raw.trim();
    if (!q || q.length > MAX || loading) return;
    const history = buildHistory(messagesRef.current);
    const userMsg: ChatMessage = { id: ++idRef.current, role: 'user', text: q };
    const asst: ChatMessage = { id: ++idRef.current, role: 'assistant', text: '', status: 'streaming' };
    stickRef.current = true;
    setMessages((ms) => capMessages([...ms, userMsg, asst]));
    setQuestion('');
    void run(asst.id, q, history);
  }

  function retry(assistantId: number) {
    if (loading) return;
    const idx = messagesRef.current.findIndex((m) => m.id === assistantId);
    const u = messagesRef.current[idx - 1];
    if (idx < 1 || u?.role !== 'user') return;
    const history = buildHistory(messagesRef.current.slice(0, idx - 1));
    void run(assistantId, u.text, history);
  }

  /** Leaves the current conversation (aborting any stream, keeping partial text as "stopped") and loads another. */
  function loadConversation(id: string, msgs: ChatMessage[], opts: { saveCurrent: boolean }) {
    const wasStreaming = messagesRef.current.some((m) => m.status === 'streaming');
    if (opts.saveCurrent && messagesRef.current.length > 0) {
      const settled = messagesRef.current.map((m) =>
        m.status === 'streaming' ? { ...m, status: 'stopped' as const, stage: undefined } : m,
      );
      if (wasStreaming || dirtyRef.current) commit(activeIdRef.current, settled);
    }
    dirtyRef.current = false;
    // Switch first so that the aborted stream's late events are ignored (see `live` in run).
    setActiveId(id);
    abortRef.current?.abort();
    messagesRef.current = msgs;
    setMessagesState(msgs);
    idRef.current = msgs.reduce((n, m) => Math.max(n, m.id), 0);
    setQuestion('');
    setShowJump(false);
    stickRef.current = true;
  }

  function goChat() {
    if (window.location.hash !== '#/') window.location.hash = '#/';
    setPage('chat');
    setDrawerOpen(false);
  }

  function newChat() {
    if (messagesRef.current.length > 0) loadConversation(newConversationId(), [], { saveCurrent: true });
    goChat();
  }

  function selectConversation(id: string) {
    if (id !== activeIdRef.current) {
      const conv = conversationsRef.current.find((c) => c.id === id);
      if (conv) loadConversation(id, conv.messages, { saveCurrent: true });
    }
    goChat();
  }

  function openAccuracy() {
    window.location.hash = '#/accuracy';
    setPage('accuracy');
    setDrawerOpen(false);
  }

  function deleteConversation(id: string) {
    if (id === activeIdRef.current) loadConversation(newConversationId(), [], { saveCurrent: false });
    applyConversations(conversationsRef.current.filter((c) => c.id !== id));
  }

  function clearAll() {
    loadConversation(newConversationId(), [], { saveCurrent: false });
    applyConversations([]);
    goChat();
  }

  function onKeyDown(e: KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit(question);
    }
  }

  const sidebar = (
    <SidebarContent
      conversations={conversations}
      activeId={activeId}
      page={page}
      onNewChat={newChat}
      onSelect={selectConversation}
      onAccuracy={openAccuracy}
      onDelete={deleteConversation}
      onClearAll={clearAll}
    />
  );

  return (
    <Box sx={{ height: '100dvh', display: 'flex', bgcolor: 'background.default' }}>
      {isDesktop ? (
        <Drawer
          variant="permanent"
          sx={{ width: SIDEBAR_WIDTH, flexShrink: 0, '& .MuiDrawer-paper': { width: SIDEBAR_WIDTH, boxSizing: 'border-box' } }}
        >
          {sidebar}
        </Drawer>
      ) : (
        <Drawer
          variant="temporary"
          open={drawerOpen}
          onClose={() => setDrawerOpen(false)}
          sx={{ '& .MuiDrawer-paper': { width: SIDEBAR_WIDTH, maxWidth: '85vw', boxSizing: 'border-box' } }}
        >
          {sidebar}
        </Drawer>
      )}

      <Box sx={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
        {!isDesktop && (
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, px: 1, height: 48, flexShrink: 0, borderBottom: 1, borderColor: 'divider' }}>
            <IconButton aria-label="เปิดเมนู" edge="start" onClick={() => setDrawerOpen(true)}>
              <MenuIcon />
            </IconButton>
            <Typography sx={{ fontWeight: 600 }}>NitiRAG</Typography>
          </Box>
        )}

        {page === 'accuracy' && (
          <Box sx={{ flex: 1, minHeight: 0, overflow: 'auto' }}>
            <Suspense fallback={null}>
              <AccuracyPage />
            </Suspense>
          </Box>
        )}

        <Box
          component="main"
          sx={{ flex: 1, minHeight: 0, display: page === 'chat' ? 'flex' : 'none', flexDirection: 'column', position: 'relative' }}
        >
          <Box ref={threadRef} onScroll={onThreadScroll} role="log" aria-label="บทสนทนา" sx={{ flex: 1, minHeight: 0, overflowY: 'auto', py: 2 }}>
            <Box sx={{ ...COLUMN_SX, minHeight: messages.length === 0 ? '100%' : undefined }}>
              {messages.length === 0 ? (
                <Box sx={{ minHeight: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', py: { xs: 2, sm: 4 } }}>
                  <Paper variant="outlined" sx={{ p: { xs: 2.5, sm: 4 }, borderRadius: 4, maxWidth: 640, width: '100%' }}>
                    <Stack direction="row" spacing={1.5} sx={{ alignItems: 'center', mb: 1.5 }}>
                      <GavelIcon color="primary" />
                      <Typography variant="h6" component="h2">
                        ผู้ช่วยตอบคำถามกฎหมายธุรกิจไทย
                      </Typography>
                    </Stack>
                    <Typography sx={{ mb: 1 }}>
                      ถามเรื่อง<b>ห้างหุ้นส่วน บริษัท และกฎหมายพาณิชย์</b>เป็นภาษาไทยได้เลย ระบบจะค้นจากคลังกฎหมาย 35 ฉบับ
                      (5,127 มาตรา) แล้วตอบพร้อม<b>บอกเลขมาตราที่ใช้อ้างอิง</b> ให้กดดูตัวบทได้ทุกครั้ง
                    </Typography>
                    <Typography sx={{ mb: 1 }} lang="en">
                      You can also ask in English — answers cite the Thai statute sections.
                    </Typography>
                    <Typography color="text.secondary" variant="body2" sx={{ mb: 2.5 }}>
                      คุยต่อเนื่องได้ เช่น ถามต่อว่า “แล้วถ้าเป็นบริษัทมหาชนล่ะ” ถ้าในคลังไม่มีมาตราที่ตอบได้ ระบบจะบอกตรง ๆ
                      ว่าไม่พบ แทนการเดา · เป็นเดโม ไม่ใช่คำปรึกษาทางกฎหมาย
                    </Typography>
                    <Typography variant="subtitle2" sx={{ mb: 1 }}>
                      ไม่รู้จะเริ่มถามอะไร? ลองกดคำถามด้านล่าง
                    </Typography>
                    <Stack spacing={1.5} aria-label="คำถามแนะนำ">
                      {SUGGESTIONS.map((g) => (
                        <Box key={g.topic}>
                          <Typography variant="caption" color="text.secondary">
                            {g.topic}
                          </Typography>
                          <Stack direction="row" sx={{ flexWrap: 'wrap', gap: 1, mt: 0.5 }}>
                            {g.questions.map((q) => (
                              <Chip
                                key={q}
                                label={q}
                                variant="outlined"
                                onClick={() => submit(q)}
                                sx={{ height: 'auto', py: 0.75, '& .MuiChip-label': { whiteSpace: 'normal' } }}
                              />
                            ))}
                          </Stack>
                        </Box>
                      ))}
                    </Stack>
                  </Paper>
                </Box>
              ) : (
                messages.map((m, i) =>
                  m.role === 'user' ? (
                    <UserBubble key={m.id} message={m} />
                  ) : (
                    <AssistantBubble
                      key={m.id}
                      message={m}
                      userText={messages[i - 1]?.text ?? ''}
                      onRetry={() => retry(m.id)}
                      retryDisabled={loading}
                    />
                  ),
                )
              )}
            </Box>
          </Box>

          {showJump && (
            <Fab
              variant="extended"
              size="small"
              color="primary"
              onClick={jumpToBottom}
              sx={{ position: 'absolute', bottom: 112, left: '50%', transform: 'translateX(-50%)' }}
            >
              ข้อความใหม่ ↓
            </Fab>
          )}

          <Box
            component="form"
            onSubmit={(e) => {
              e.preventDefault();
              submit(question);
            }}
            sx={{ ...COLUMN_SX, pt: 1, pb: 'max(12px, env(safe-area-inset-bottom))' }}
          >
            <Paper
              elevation={3}
              sx={{
                display: 'flex',
                alignItems: 'flex-end',
                gap: 1,
                pl: 2.5,
                pr: 1,
                py: 1,
                borderRadius: '24px',
                border: 1,
                borderColor: tooLong ? 'error.main' : 'divider',
                '&:focus-within': { borderColor: tooLong ? 'error.main' : 'primary.main' },
              }}
            >
              <InputBase
                id="q"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={onKeyDown}
                multiline
                minRows={1}
                maxRows={8}
                fullWidth
                sx={{ py: 0.75 }}
                inputProps={{ 'aria-label': 'คำถามของคุณ' }}
              />
              {question.length > COUNTER_FROM && (
                <Typography variant="caption" color={tooLong ? 'error' : 'text.secondary'} sx={{ alignSelf: 'center', whiteSpace: 'nowrap' }}>
                  {question.length}/{MAX}
                </Typography>
              )}
              {loading ? (
                <IconButton aria-label="หยุด" color="error" onClick={() => abortRef.current?.abort()} sx={{ bgcolor: 'action.hover' }}>
                  <StopIcon />
                </IconButton>
              ) : (
                <IconButton
                  aria-label="ส่ง"
                  type="submit"
                  disabled={!question.trim() || tooLong}
                  sx={{ bgcolor: 'primary.main', color: 'primary.contrastText', '&:hover': { bgcolor: 'primary.dark' }, '&.Mui-disabled': { bgcolor: 'action.disabledBackground' } }}
                >
                  <SendIcon />
                </IconButton>
              )}
            </Paper>
          </Box>
        </Box>
      </Box>
    </Box>
  );
}
