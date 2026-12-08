import { Alert, Avatar, Box, Button, Chip, LinearProgress, Stack, Typography } from '@mui/material';
import GavelIcon from '@mui/icons-material/Gavel';
import type { Stage } from '../api';
import type { ChatMessage } from '../chat/model';
import { detectLanguage } from '../chat/language';
import CitationList from './CitationList';

export const STAGE_TEXT: Record<Stage, string> = {
  condensing: 'กำลังทำความเข้าใจคำถามต่อเนื่อง…',
  retrieving: 'กำลังค้นหามาตรา…',
  generating: 'กำลังเรียบเรียงคำตอบ…',
};

export const STAGE_TEXT_EN: Record<Stage, string> = {
  condensing: 'Understanding your question…',
  retrieving: 'Searching the law…',
  generating: 'Writing the answer…',
};

const cursorSx = {
  '@keyframes blink': { '50%': { opacity: 0 } },
  display: 'inline-block',
  width: '0.5em',
  animation: 'blink 1s step-end infinite',
  '@media (prefers-reduced-motion: reduce)': { animation: 'none' },
};

export function UserBubble({ message }: { message: ChatMessage }) {
  return (
    <Box sx={{ display: 'flex', justifyContent: 'flex-end', mb: 2 }}>
      <Box
        sx={{
          maxWidth: { xs: '88%', sm: '80%' },
          px: 2,
          py: 1,
          borderRadius: '20px',
          bgcolor: (t) => (t.palette.mode === 'dark' ? '#3a3938' : '#efece3'),
          color: 'text.primary',
          whiteSpace: 'pre-wrap',
          overflowWrap: 'anywhere',
        }}
      >
        <Box component="span" sx={{ position: 'absolute', left: -9999 }}>
          คำถาม:{' '}
        </Box>
        {message.text}
      </Box>
    </Box>
  );
}

export function AssistantBubble({
  message,
  userText,
  onRetry,
  retryDisabled,
}: {
  message: ChatMessage;
  userText: string;
  onRetry: () => void;
  retryDisabled: boolean;
}) {
  const { status, data } = message;
  const streaming = status === 'streaming';
  const standalone = data?.standalone_question ?? message.standalone;
  const showStandalone = !!standalone && standalone.trim() !== userText.trim();
  const body = data ? data.answer : message.text;
  // Final answers carry the server's verdict (missing on old servers -> Thai); while streaming, mirror the rule.
  const en = (data ? (data.language ?? 'th') : detectLanguage(userText)) === 'en';

  return (
    <Box sx={{ display: 'flex', gap: 1.5, mb: 3, alignItems: 'flex-start' }}>
      <Avatar sx={{ width: 28, height: 28, bgcolor: 'primary.main', mt: 0.25 }} aria-hidden="true">
        <GavelIcon sx={{ fontSize: 16 }} />
      </Avatar>
      <Box
        sx={{
          flex: 1,
          minWidth: 0,
          pt: 0.25,
        }}
      >
        {streaming && message.stage && (
          <Box role="status" aria-live="polite" sx={{ mb: message.text ? 1 : 0, minWidth: 200 }}>
            <Typography variant="body2" color="text.secondary" gutterBottom>
              {(en ? STAGE_TEXT_EN : STAGE_TEXT)[message.stage]}
            </Typography>
            {!message.text && <LinearProgress />}
          </Box>
        )}
        {data && !data.is_answerable && (
          <Chip size="small" color="warning" label={en ? 'Not enough information in the law corpus' : 'ไม่พบข้อมูลเพียงพอในคลังกฎหมาย'} sx={{ mb: 1 }} />
        )}
        {(body || streaming) && (
          <Typography sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
            {body}
            {streaming && (
              <Box component="span" aria-hidden="true" data-testid="cursor" sx={cursorSx}>
                ▍
              </Box>
            )}
          </Typography>
        )}
        {status === 'stopped' && (
          <Typography variant="body2" color="text.secondary" sx={{ fontStyle: 'italic' }}>
            (หยุดแล้ว)
          </Typography>
        )}
        {status === 'error' && (
          <Alert
            severity="error"
            sx={{ mt: body ? 1 : 0 }}
            action={
              <Button color="inherit" size="small" disabled={retryDisabled} onClick={onRetry}>
                ลองอีกครั้ง
              </Button>
            }
          >
            {message.error}
          </Alert>
        )}
        {data && data.dropped_citations.length > 0 && (
          <Alert severity="warning" role="note" sx={{ mt: 2 }}>
            {en
              ? `Warning: ${data.dropped_citations.length} unverifiable citation(s) were removed (`
              : `คำเตือน: ระบบตัดการอ้างอิงที่ตรวจสอบไม่ได้ออก ${data.dropped_citations.length} รายการ (`}
            {data.dropped_citations.join(', ')})
          </Alert>
        )}
        {data && <CitationList citations={data.citations} lang={en ? 'en' : 'th'} />}
        {showStandalone && (
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1, overflowWrap: 'anywhere' }}>
            {en ? 'Searched in Thai as:' : 'ค้นหาด้วย:'} {standalone}
          </Typography>
        )}
        {data && (
          <Stack component="footer" direction="row" sx={{ mt: 0.5 }}>
            <Typography variant="caption" color="text.secondary">
              {data.latency_ms} ms · {data.model}
            </Typography>
          </Stack>
        )}
      </Box>
    </Box>
  );
}
