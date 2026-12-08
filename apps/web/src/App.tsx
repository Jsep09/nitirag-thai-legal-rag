import { lazy, Suspense, useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  AppBar,
  Box,
  Button,
  Chip,
  Container,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  Fab,
  IconButton,
  Paper,
  Stack,
  Tab,
  Tabs,
  TextField,
  Toolbar,
  Typography,
} from '@mui/material';
import SendIcon from '@mui/icons-material/Send';
import StopIcon from '@mui/icons-material/Stop';
import AddCommentIcon from '@mui/icons-material/AddComment';
import GavelIcon from '@mui/icons-material/Gavel';
import { askStream } from './api';
import { AssistantBubble, UserBubble } from './components/MessageBubble';
import { buildHistory, capMessages, loadMessages, saveMessages, type ChatMessage } from './chat/model';

const AccuracyPage = lazy(() => import('./pages/AccuracyPage'));
const tabFromHash = () => (window.location.hash.startsWith('#/accuracy') ? 'accuracy' : 'chat');

const MAX = 1000;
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
];

export default function App() {
  const [tab, setTab] = useState<'chat' | 'accuracy'>(tabFromHash);
  useEffect(() => {
    const on = () => setTab(tabFromHash());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);

  const [messages, setMessagesState] = useState<ChatMessage[]>(loadMessages);
  const messagesRef = useRef(messages);
  const setMessages = useCallback((fn: (m: ChatMessage[]) => ChatMessage[]) => {
    messagesRef.current = fn(messagesRef.current);
    setMessagesState(messagesRef.current);
  }, []);
  const patch = useCallback(
    (id: number, p: Partial<ChatMessage>) =>
      setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...p } : m))),
    [setMessages],
  );

  const [question, setQuestion] = useState('');
  const [confirmNew, setConfirmNew] = useState(false);
  const [showJump, setShowJump] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const idRef = useRef(messages.reduce((n, m) => Math.max(n, m.id), 0));
  const threadRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const loading = messages.some((m) => m.status === 'streaming');
  const tooLong = question.length > MAX;

  // Persist (never while a reply is mid-stream: partial text is not kept).
  useEffect(() => {
    if (!loading) saveMessages(messages);
  }, [messages, loading]);

  // Auto-scroll to the newest content unless the user scrolled up.
  useEffect(() => {
    const el = threadRef.current;
    if (!el) return;
    if (stickRef.current) el.scrollTop = el.scrollHeight;
    else if (loading) setShowJump(true);
  }, [messages, loading, tab]);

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
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    patch(assistantId, {
      status: 'streaming',
      stage: history.length ? 'condensing' : 'retrieving',
      text: '',
      data: undefined,
      error: undefined,
      standalone: undefined,
    });
    try {
      const data = await askStream(q, {
        history,
        signal: ctrl.signal,
        onStatus: (stage, p) =>
          patch(assistantId, p.standalone_question ? { stage, standalone: p.standalone_question } : { stage }),
        onToken: (d) =>
          setMessages((ms) => ms.map((m) => (m.id === assistantId ? { ...m, text: m.text + d } : m))),
      });
      patch(assistantId, { status: 'done', stage: undefined, data, text: data.answer });
    } catch (e) {
      if (ctrl.signal.aborted) patch(assistantId, { status: 'stopped', stage: undefined });
      else
        patch(assistantId, {
          status: 'error',
          stage: undefined,
          error: e instanceof Error ? e.message : 'เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ',
        });
    } finally {
      abortRef.current = null;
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

  function newChat() {
    abortRef.current?.abort();
    setMessages(() => []);
    setQuestion('');
    setShowJump(false);
    stickRef.current = true;
    setConfirmNew(false);
  }

  function onKeyDown(e: KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit(question);
    }
  }

  return (
    <Box sx={{ height: '100dvh', display: 'flex', flexDirection: 'column' }}>
      <AppBar position="static" color="default" elevation={0} sx={{ borderBottom: 1, borderColor: 'divider' }}>
        <Toolbar variant="dense" sx={{ alignItems: 'flex-start', py: 1, gap: 1 }}>
          <Box sx={{ flex: 1, minWidth: 0 }}>
            <Typography variant="h6" component="h1" sx={{ fontSize: { xs: '1rem', sm: '1.25rem' } }}>
              NitiRAG — ถามตอบกฎหมายไทยพร้อมอ้างอิงมาตรา
            </Typography>
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
              ไม่ใช่คำปรึกษาทางกฎหมาย — เดโมจากคลังกฎหมายธุรกิจและพาณิชย์ไทย (ห้างหุ้นส่วน/บริษัท)
            </Typography>
          </Box>
          {tab === 'chat' && (
            <Button
              size="small"
              variant="outlined"
              startIcon={<AddCommentIcon />}
              onClick={() => (messages.length ? setConfirmNew(true) : newChat())}
              sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}
            >
              แชทใหม่
            </Button>
          )}
        </Toolbar>
        <Tabs
          value={tab}
          onChange={(_, v: 'chat' | 'accuracy') => {
            window.location.hash = v === 'accuracy' ? '#/accuracy' : '#/';
            setTab(v);
          }}
          sx={{ px: 2 }}
        >
          <Tab value="chat" label="แชท" />
          <Tab value="accuracy" label="ความแม่นยำ" />
        </Tabs>
      </AppBar>

      {tab === 'accuracy' && (
        <Box sx={{ flex: 1, minHeight: 0, overflow: 'auto' }}>
          <Suspense fallback={null}>
            <AccuracyPage />
          </Suspense>
        </Box>
      )}

      <Box
        component="main"
        sx={{ flex: 1, minHeight: 0, display: tab === 'chat' ? 'flex' : 'none', flexDirection: 'column', position: 'relative' }}
      >
        <Box ref={threadRef} onScroll={onThreadScroll} role="log" aria-label="บทสนทนา" sx={{ flex: 1, minHeight: 0, overflowY: 'auto', py: 2 }}>
          <Container maxWidth="md" sx={{ height: messages.length === 0 ? '100%' : undefined }}>
            {messages.length === 0 ? (
              <Box sx={{ minHeight: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', py: { xs: 2, sm: 4 } }}>
                <Paper variant="outlined" sx={{ p: { xs: 2.5, sm: 4 }, borderRadius: 3, maxWidth: 640, width: '100%' }}>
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
          </Container>
        </Box>

        {showJump && (
          <Fab
            variant="extended"
            size="small"
            color="primary"
            onClick={jumpToBottom}
            sx={{ position: 'absolute', bottom: 104, left: '50%', transform: 'translateX(-50%)' }}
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
          sx={{ borderTop: 1, borderColor: 'divider', bgcolor: 'background.paper', pb: 'env(safe-area-inset-bottom)' }}
        >
          <Container maxWidth="md" sx={{ py: 1 }}>
            <TextField
              id="q"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={onKeyDown}
              multiline
              minRows={1}
              maxRows={6}
              fullWidth
              error={tooLong}
              helperText={`${question.length}/${MAX}`}
              inputRef={inputRef}
              slotProps={{
                htmlInput: { 'aria-label': 'คำถามของคุณ' },
                formHelperText: { sx: { textAlign: 'right', mt: 0.5 } },
                input: {
                  endAdornment: loading ? (
                    <IconButton aria-label="หยุด" color="error" onClick={() => abortRef.current?.abort()}>
                      <StopIcon />
                    </IconButton>
                  ) : (
                    <IconButton aria-label="ส่ง" color="primary" type="submit" disabled={!question.trim() || tooLong}>
                      <SendIcon />
                    </IconButton>
                  ),
                  sx: { alignItems: 'flex-end' },
                },
              }}
            />
          </Container>
        </Box>
      </Box>

      <Dialog open={confirmNew} onClose={() => setConfirmNew(false)}>
        <DialogTitle>เริ่มแชทใหม่?</DialogTitle>
        <DialogContent>
          <DialogContentText>บทสนทนาปัจจุบันจะถูกล้างทั้งหมด</DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirmNew(false)}>ยกเลิก</Button>
          <Button color="error" onClick={newChat}>
            ล้างและเริ่มใหม่
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
}
