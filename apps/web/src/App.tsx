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
import { askStream } from './api';
import { AssistantBubble, UserBubble } from './components/MessageBubble';
import { buildHistory, capMessages, loadMessages, saveMessages, type ChatMessage } from './chat/model';

const AccuracyPage = lazy(() => import('./pages/AccuracyPage'));
const tabFromHash = () => (window.location.hash.startsWith('#/accuracy') ? 'accuracy' : 'chat');

const MAX = 1000;
const EXAMPLES = [
  'ห้างหุ้นส่วนสามัญจดทะเบียนต้องมีผู้ถือหุ้นขั้นต่ำกี่คน',
  'บริษัทจำกัดต้องมีผู้เริ่มก่อการอย่างน้อยกี่คน',
  'หุ้นส่วนผู้จัดการในห้างหุ้นส่วนจำกัดมีความรับผิดอย่างไร',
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
          <Container maxWidth="md">
            {messages.length === 0 ? (
              <Box sx={{ textAlign: 'center', py: { xs: 3, sm: 6 } }}>
                <Typography variant="h6" component="h2" gutterBottom>
                  ถามเรื่องกฎหมายห้างหุ้นส่วนและบริษัทได้เลย
                </Typography>
                <Typography color="text.secondary" sx={{ mb: 2 }}>
                  ตอบจากมาตราในคลังกฎหมายพร้อมอ้างอิง และถามต่อเนื่องได้ เช่น “แล้วถ้าเป็นห้างหุ้นส่วนจำกัดล่ะ”
                </Typography>
                <Stack direction="row" sx={{ flexWrap: 'wrap', gap: 1, justifyContent: 'center' }} aria-label="ตัวอย่างคำถาม">
                  {EXAMPLES.map((ex) => (
                    <Chip
                      key={ex}
                      label={ex}
                      variant="outlined"
                      onClick={() => {
                        setQuestion(ex);
                        inputRef.current?.focus();
                      }}
                    />
                  ))}
                </Stack>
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
              placeholder="พิมพ์คำถามเกี่ยวกับกฎหมายบริษัทหรือห้างหุ้นส่วน (Enter ส่ง, Shift+Enter ขึ้นบรรทัดใหม่)"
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
