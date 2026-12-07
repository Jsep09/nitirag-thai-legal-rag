import { useRef, useState, type KeyboardEvent } from 'react';
import {
  Alert,
  AppBar,
  Box,
  Button,
  Chip,
  Container,
  IconButton,
  LinearProgress,
  Stack,
  TextField,
  Toolbar,
  Typography,
} from '@mui/material';
import SendIcon from '@mui/icons-material/Send';
import StopIcon from '@mui/icons-material/Stop';
import { askStream, type AnswerResponse, type Stage } from './api';
import AnswerCard from './components/AnswerCard';

const MAX = 1000;
const EXAMPLES = [
  'ห้างหุ้นส่วนสามัญจดทะเบียนต้องมีผู้ถือหุ้นขั้นต่ำกี่คน',
  'บริษัทจำกัดต้องมีผู้เริ่มก่อการอย่างน้อยกี่คน',
  'หุ้นส่วนผู้จัดการในห้างหุ้นส่วนจำกัดมีความรับผิดอย่างไร',
];
const STAGE_TEXT: Record<Stage, string> = {
  retrieving: 'กำลังค้นหามาตรา…',
  generating: 'กำลังเรียบเรียงคำตอบ…',
};

interface Entry {
  id: number;
  question: string;
  data: AnswerResponse;
}

export default function App() {
  const [question, setQuestion] = useState('');
  const [stage, setStage] = useState<Stage | null>(null);
  const [pending, setPending] = useState<{ question: string; text: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<Entry[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const lastQ = useRef('');
  const idRef = useRef(0);
  const loading = stage !== null;
  const tooLong = question.length > MAX;

  async function submit(q: string) {
    q = q.trim();
    if (!q || q.length > MAX || loading) return;
    lastQ.current = q;
    setError(null);
    setStage('retrieving');
    setPending({ question: q, text: '' });
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const data = await askStream(q, {
        onStatus: setStage,
        onToken: (d) => setPending((p) => (p ? { ...p, text: p.text + d } : p)),
        signal: ctrl.signal,
      });
      setHistory((h) => [{ id: ++idRef.current, question: q, data }, ...h]);
      setQuestion('');
    } catch (e) {
      if (!ctrl.signal.aborted) setError(e instanceof Error ? e.message : 'เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ');
    } finally {
      setStage(null);
      setPending(null);
      abortRef.current = null;
    }
  }

  function onKeyDown(e: KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void submit(question);
    }
  }

  return (
    <>
      <AppBar position="static" color="default" elevation={0} sx={{ borderBottom: 1, borderColor: 'divider' }}>
        <Toolbar sx={{ flexDirection: 'column', alignItems: 'flex-start', py: 1.5 }}>
          <Typography variant="h6" component="h1">
            NitiRAG — ถามตอบกฎหมายไทยพร้อมอ้างอิงมาตรา
          </Typography>
          <Typography variant="body2" color="text.secondary">
            ไม่ใช่คำปรึกษาทางกฎหมาย — เดโมจากคลังกฎหมายธุรกิจและพาณิชย์ไทย (ห้างหุ้นส่วน/บริษัท)
          </Typography>
        </Toolbar>
      </AppBar>

      <Container maxWidth="md" component="main" sx={{ py: 3 }}>
        <Box
          component="form"
          onSubmit={(e) => {
            e.preventDefault();
            void submit(question);
          }}
        >
          <TextField
            id="q"
            label="คำถามของคุณ"
            placeholder="พิมพ์คำถามเกี่ยวกับกฎหมายบริษัทหรือห้างหุ้นส่วน (Enter เพื่อส่ง, Shift+Enter ขึ้นบรรทัดใหม่)"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={onKeyDown}
            multiline
            minRows={3}
            fullWidth
            error={tooLong}
            helperText={`${question.length}/${MAX}`}
            slotProps={{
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
          <Stack direction="row" sx={{ mt: 1, flexWrap: "wrap", gap: 1 }} aria-label="ตัวอย่างคำถาม">
            {EXAMPLES.map((ex) => (
              <Chip key={ex} label={ex} variant="outlined" disabled={loading} onClick={() => setQuestion(ex)} />
            ))}
          </Stack>
        </Box>

        <Box role="status" aria-live="polite" sx={{ my: 2, minHeight: 28 }}>
          {stage && (
            <>
              <Typography variant="body2" color="text.secondary" gutterBottom>
                {STAGE_TEXT[stage]}
              </Typography>
              <LinearProgress />
            </>
          )}
        </Box>

        {error && (
          <Alert
            severity="error"
            sx={{ mb: 2 }}
            action={
              <Button color="inherit" size="small" onClick={() => void submit(lastQ.current)}>
                ลองอีกครั้ง
              </Button>
            }
          >
            {error}
          </Alert>
        )}

        {pending && pending.text && <AnswerCard question={pending.question} streamingText={pending.text} />}
        {history.map((h) => (
          <AnswerCard key={h.id} question={h.question} data={h.data} />
        ))}
      </Container>
    </>
  );
}
