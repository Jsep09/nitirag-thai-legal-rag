import { Alert, Box, Card, CardContent, Chip, Typography } from '@mui/material';
import type { AnswerResponse } from '../api';
import CitationList from './CitationList';

const cursorSx = {
  '@keyframes blink': { '50%': { opacity: 0 } },
  display: 'inline-block',
  width: '0.5em',
  animation: 'blink 1s step-end infinite',
  '@media (prefers-reduced-motion: reduce)': { animation: 'none' },
};

export default function AnswerCard({
  question,
  data,
  streamingText,
}: {
  question: string;
  data?: AnswerResponse;
  streamingText?: string;
}) {
  return (
    <Card variant="outlined" sx={{ mb: 2 }}>
      <CardContent>
        <Typography sx={{ fontWeight: 600 }} gutterBottom>
          <Box component="span" sx={{ position: 'absolute', left: -9999 }}>
            คำถาม:{' '}
          </Box>
          {question}
        </Typography>
        {data && !data.is_answerable && (
          <Chip size="small" color="warning" label="ไม่พบข้อมูลเพียงพอในคลังกฎหมาย" sx={{ mb: 1 }} />
        )}
        <Typography sx={{ whiteSpace: 'pre-wrap' }}>
          {data ? data.answer : streamingText}
          {!data && (
            <Box component="span" aria-hidden="true" data-testid="cursor" sx={cursorSx}>
              ▍
            </Box>
          )}
        </Typography>
        {data && data.dropped_citations.length > 0 && (
          <Alert severity="warning" role="note" sx={{ mt: 2 }}>
            คำเตือน: ระบบตัดการอ้างอิงที่ตรวจสอบไม่ได้ออก {data.dropped_citations.length} รายการ (
            {data.dropped_citations.join(', ')})
          </Alert>
        )}
        {data && <CitationList citations={data.citations} />}
        {data && (
          <Typography variant="caption" color="text.secondary" component="footer" sx={{ display: 'block', mt: 2 }}>
            {data.latency_ms} ms · {data.model}
          </Typography>
        )}
      </CardContent>
    </Card>
  );
}
