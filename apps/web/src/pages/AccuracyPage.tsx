import { useEffect, useState, type ReactNode } from 'react';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Card,
  CardContent,
  CircularProgress,
  Container,
  Link,
  Stack,
  Switch,
  FormControlLabel,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
  useTheme,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import { BarChart } from '@mui/x-charts/BarChart';
import { LineChart } from '@mui/x-charts/LineChart';
import type { Mode, RetrievalRow, Suite } from './types';

const MODE_ORDER: Mode[] = ['dense', 'bm25', 'hybrid', 'hybrid_rerank'];
const MODE_NAME: Record<Mode, string> = {
  dense: 'ค้นหาด้วยความหมาย (Dense)',
  bm25: 'ค้นหาด้วยคำ (BM25)',
  hybrid: 'ผสมสองวิธี (Hybrid)',
  hybrid_rerank: 'ผสม + ให้ AI จัดอันดับ (ใช้จริง)',
};
const COLORS = {
  light: { dense: '#257de0', bm25: '#f47230', hybrid: '#00b894', hybrid_rerank: '#f2a600' },
  dark: { dense: '#338ced', bm25: '#e76624', hybrid: '#00a888', hybrid_rerank: '#d28e05' },
};
const USD_TO_THB = 35;
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const pctAxis = (v: number | null) => (v == null ? '' : `${Math.round(v * 100)}%`);
const CHART_H = 300;

function useSuite() {
  const [state, setState] = useState<{ status: 'loading' | 'empty' | 'ready'; data?: Suite }>({ status: 'loading' });
  useEffect(() => {
    let alive = true;
    fetch('/eval/suite.json')
      .then(async (r) => {
        if (!r.ok) throw new Error(String(r.status));
        const data = (await r.json()) as Suite;
        if (!Array.isArray(data.retrieval) || data.retrieval.length === 0) throw new Error('bad');
        return data;
      })
      .then((data) => alive && setState({ status: 'ready', data }))
      .catch(() => alive && setState({ status: 'empty' }));
    return () => {
      alive = false;
    };
  }, []);
  return state;
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Card variant="outlined" component="section" sx={{ mb: 3 }}>
      <CardContent>
        <Typography variant="h6" component="h2" gutterBottom>
          {title}
        </Typography>
        {children}
      </CardContent>
    </Card>
  );
}

function DataTable({ caption, head, rows }: { caption: string; head: string[]; rows: (string | number)[][] }) {
  return (
    <Box sx={{ overflowX: 'auto' }}>
      <Table size="small" aria-label={caption}>
        <TableHead>
          <TableRow>
            {head.map((h) => (
              <TableCell key={h}>{h}</TableCell>
            ))}
          </TableRow>
        </TableHead>
        <TableBody>
          {rows.map((r) => (
            <TableRow key={String(r[0])}>
              {r.map((c, i) => (
                <TableCell key={i}>{c}</TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Box>
  );
}

function ChartBlock({ label, chart, table }: { label: string; chart: ReactNode; table: ReactNode }) {
  const [asTable, setAsTable] = useState(false);
  return (
    <Box>
      <FormControlLabel
        control={<Switch checked={asTable} onChange={(e) => setAsTable(e.target.checked)} />}
        label={`ดูเป็นตาราง`}
        slotProps={{ typography: { variant: 'body2' } }}
        aria-label={`ดูเป็นตาราง: ${label}`}
      />
      {asTable ? table : <Box role="img" aria-label={label}>{chart}</Box>}
    </Box>
  );
}

function Stat({ value, label, small }: { value: string; label: string; small?: string }) {
  return (
    <Card variant="outlined" sx={{ flex: '1 1 200px' }}>
      <CardContent>
        <Typography variant="h4" component="p" sx={{ fontWeight: 700 }}>
          {value}
        </Typography>
        <Typography variant="body2">{label}</Typography>
        {small && (
          <Typography variant="caption" color="text.secondary">
            {small}
          </Typography>
        )}
      </CardContent>
    </Card>
  );
}

const GLOSSARY: [string, string][] = [
  ['Hit@k', 'ถามว่า "ใน k อันดับแรกที่ระบบหยิบมา มีมาตราที่ถูกต้องอย่างน้อยหนึ่งมาตราไหม" เหมือนหาหนังสือในชั้น ถ้าเปิดดู 5 เล่มแรกแล้วเจอเล่มที่ต้องการ ก็นับว่า "เจอ"'],
  ['Recall@k', 'จากมาตราที่ถูกต้องทั้งหมด ระบบหาเจอกี่เปอร์เซ็นต์ใน k อันดับแรก เหมือนข้อสอบที่มีคำตอบถูก 4 ข้อ ถ้าหาเจอ 3 ข้อ ก็ได้ 75%'],
  ['MRR', 'ยิ่งเจอคำตอบที่ถูกใกล้อันดับ 1 ยิ่งได้คะแนนสูง เหมือนผลค้นหาใน Google ที่เราอยากให้คำตอบอยู่บนสุด ไม่ใช่ต้องเลื่อนลงไปไกล ๆ'],
  ['nDCG', 'คะแนนความเรียงลำดับ ให้น้ำหนักกับอันดับต้น ๆ มากกว่าอันดับท้าย ๆ เหมือนร้านอาหารที่ควรเสิร์ฟจานสำคัญก่อน ไม่ใช่เสิร์ฟทีหลังสุด'],
  ['Citation precision / recall / F1', 'Precision คือมาตราที่ระบบอ้างอิง ถูกกี่เปอร์เซ็นต์ (อ้างมาแล้วไม่ผิดเยอะ) Recall คือมาตราที่ควรอ้าง ระบบอ้างครบกี่เปอร์เซ็นต์ F1 คือคะแนนรวมสองค่านี้เข้าด้วยกัน เหมือนนักเรียนที่ต้องทั้งตอบไม่ผิดและตอบไม่ตกหล่น'],
  ['p50 / p95', 'p50 คือเวลาที่คำถามทั่วไปใช้ (ครึ่งหนึ่งเร็วกว่านี้) p95 คือเวลาในวันที่ช้าหน่อย (95% เร็วกว่านี้) เหมือนเวลาเดินทางไปทำงาน ปกติ 30 นาที แต่วันรถติดอาจ 60 นาที'],
];

function Content({ suite }: { suite: Suite }) {
  const theme = useTheme();
  const palette = COLORS[theme.palette.mode === 'dark' ? 'dark' : 'light'];
  const rows: RetrievalRow[] = MODE_ORDER.map((m) => suite.retrieval.find((r) => r.mode === m)).filter(
    (r): r is RetrievalRow => !!r,
  );
  const best = rows.reduce((a, b) => ((b.metrics['recall@5'] ?? 0) > (a.metrics['recall@5'] ?? 0) ? b : a), rows[0]);
  const e2e = suite.e2e;
  const nQ = best.n;
  const barSx = { '& .MuiChartsGrid-line': { strokeOpacity: 0.25 } };
  const yPct = [{ min: 0, max: 1, valueFormatter: pctAxis }];
  const pctFmt = (v: number | null) => (v == null ? '' : pct(v));

  // b: grouped by metric, series = mode
  const accMetrics: [string, string][] = [
    ['hit@5', 'Hit@5'],
    ['recall@5', 'Recall@5'],
    ['mrr', 'MRR'],
    ['ndcg@10', 'nDCG@10'],
  ];
  const modeSeries = rows.map((r) => ({
    label: MODE_NAME[r.mode],
    data: accMetrics.map(([k]) => r.metrics[k] ?? 0),
    color: palette[r.mode],
    valueFormatter: pctFmt,
  }));

  const ks = [1, 3, 5, 10];
  const lineSeries = rows.map((r) => ({
    label: MODE_NAME[r.mode],
    data: ks.map((k) => r.metrics[`recall@${k}`] ?? 0),
    color: palette[r.mode],
    valueFormatter: pctFmt,
    showMark: true,
  }));

  const latSeries = (['p50', 'p95'] as const).map((p, i) => ({
    label: p,
    data: rows.map((r) => r.latency_ms[p]),
    color: i === 0 ? palette.dense : palette.bm25,
    valueFormatter: (v: number | null) => (v == null ? '' : `${v} ms`),
  }));

  return (
    <>
      <Section title="สรุปผลโดยรวม">
        <Typography variant="body2" sx={{ mb: 2 }}>
          เราทดสอบแชทบอทตัวนี้ด้วยชุดข้อสอบกฎหมายไทยจริง{' '}
          <Link href="https://arxiv.org/abs/2502.10868" target="_blank" rel="noopener noreferrer">
            NitiBench-CCL จาก VISTEC (EMNLP 2025)
          </Link>{' '}
          จำนวน {nQ.toLocaleString('th-TH')} คำถาม
        </Typography>
        <Stack direction="row" sx={{ flexWrap: 'wrap', gap: 2 }}>
          <Stat
            value={pct(best.metrics['hit@5'] ?? 0)}
            label="หามาตราที่ถูกต้องเจอใน 5 อันดับแรก"
            small={`วิธีที่ดีที่สุด: ${MODE_NAME[best.mode]}`}
          />
          {e2e && (
            <>
              <Stat value={pct(e2e.metrics.citation_f1 ?? 0)} label="อ้างอิงมาตราถูกต้อง (Citation F1)" />
              <Stat value={`${(e2e.latency_ms.p50 / 1000).toFixed(1)} วินาที`} label="ตอบเฉลี่ย (p50)" />
              {e2e.cost_usd_per_query != null && (
                <Stat
                  value={`~฿${(e2e.cost_usd_per_query * USD_TO_THB).toFixed(3)}`}
                  label="ค่าใช้จ่ายต่อคำถาม (ประมาณ)"
                  small={`≈ $${e2e.cost_usd_per_query} ต่อคำถาม (คิด 1 ดอลลาร์ ≈ ${USD_TO_THB} บาท)`}
                />
              )}
            </>
          )}
        </Stack>
      </Section>

      <Section title="ระบบหามาตราถูกไหม">
        <ChartBlock
          label="กราฟเปรียบเทียบความแม่นยำในการค้นหามาตราของแต่ละวิธี"
          chart={
            <BarChart
              height={CHART_H}
              xAxis={[{ scaleType: 'band', data: accMetrics.map(([, l]) => l), categoryGapRatio: 0.4, barGapRatio: 0.1 }]}
              yAxis={yPct}
              series={modeSeries}
              grid={{ horizontal: true }}
              sx={barSx}
            />
          }
          table={
            <DataTable
              caption="ความแม่นยำในการค้นหามาตรา"
              head={['วิธีค้นหา', ...accMetrics.map(([, l]) => l)]}
              rows={rows.map((r) => [MODE_NAME[r.mode], ...accMetrics.map(([k]) => pct(r.metrics[k] ?? 0))])}
            />
          }
        />
        <Box component="ul" sx={{ pl: 3, mb: 0 }}>
          <li>Hit@5 คือโอกาสที่มาตราที่ถูกต้องอยู่ใน 5 อันดับแรกที่ระบบหยิบมา</li>
          <li>ยิ่งแท่งสูงยิ่งดี และสูงสุดคือ 100%</li>
          <li>การผสมสองวิธี (Hybrid) มักให้ผลดีกว่าใช้วิธีเดียว เพราะวิธีหนึ่งเข้าใจความหมาย อีกวิธีจับคำตรงตัว</li>
        </Box>
      </Section>

      <Section title="ยิ่งดูหลายผลลัพธ์ ยิ่งเจอครบไหม">
        <ChartBlock
          label="กราฟเส้น Recall เมื่อดูผลลัพธ์ 1, 3, 5 และ 10 อันดับแรก"
          chart={
            <LineChart
              height={CHART_H}
              xAxis={[{ scaleType: 'point', data: ks.map((k) => `k=${k}`) }]}
              yAxis={yPct}
              series={lineSeries}
              grid={{ horizontal: true }}
              sx={barSx}
            />
          }
          table={
            <DataTable
              caption="Recall ที่ k อันดับแรก"
              head={['วิธีค้นหา', ...ks.map((k) => `Recall@${k}`)]}
              rows={rows.map((r) => [MODE_NAME[r.mode], ...ks.map((k) => pct(r.metrics[`recall@${k}`] ?? 0))])}
            />
          }
        />
        <Typography variant="body2">
          เมื่อให้ระบบหยิบมามากขึ้น (k มากขึ้น) โอกาสเจอมาตราที่ถูกต้องครบก็สูงขึ้น แต่ก็มีเรื่องที่ไม่เกี่ยวปนมามากขึ้นด้วย
        </Typography>
      </Section>

      {e2e && (
        <Section title="คำตอบอ้างอิงมาตราถูกต้องแค่ไหน">
          <ChartBlock
            label="กราฟความถูกต้องของการอ้างอิงมาตราในคำตอบ"
            chart={
              <BarChart
                height={CHART_H}
                xAxis={[{ scaleType: 'band', data: ['Precision', 'Recall', 'F1'], categoryGapRatio: 0.6 }]}
                yAxis={yPct}
                series={[
                  {
                    label: 'การอ้างอิงมาตรา',
                    data: [e2e.metrics.citation_precision ?? 0, e2e.metrics.citation_recall ?? 0, e2e.metrics.citation_f1 ?? 0],
                    color: palette[(e2e.mode as Mode) in palette ? (e2e.mode as Mode) : 'hybrid'],
                    valueFormatter: pctFmt,
                  },
                ]}
                grid={{ horizontal: true }}
                sx={barSx}
              />
            }
            table={
              <DataTable
                caption="ความถูกต้องของการอ้างอิง"
                head={['ตัวชี้วัด', 'ค่า']}
                rows={[
                  ['Precision', pct(e2e.metrics.citation_precision ?? 0)],
                  ['Recall', pct(e2e.metrics.citation_recall ?? 0)],
                  ['F1', pct(e2e.metrics.citation_f1 ?? 0)],
                ]}
              />
            }
          />
          <Typography variant="body2">
            บอทตอบได้ {pct(e2e.metrics.answerable_rate ?? 0)} ของคำถาม และมีการอ้างมาตราที่ไม่มีอยู่จริงแล้วถูกตัดทิ้ง{' '}
            {pct(e2e.metrics.dropped_citation_rate ?? 0)}
          </Typography>
        </Section>
      )}

      <Section title="เร็วแค่ไหน">
        <ChartBlock
          label="กราฟเวลาในการค้นหามาตรา p50 และ p95 เป็นมิลลิวินาที"
          chart={
            <BarChart
              height={CHART_H}
              xAxis={[{ scaleType: 'band', data: rows.map((r) => MODE_NAME[r.mode]), categoryGapRatio: 0.5, barGapRatio: 0.1 }]}
              yAxis={[{ min: 0, valueFormatter: (v: number | null) => (v == null ? '' : `${v} ms`) }]}
              series={latSeries}
              grid={{ horizontal: true }}
              sx={barSx}
            />
          }
          table={
            <DataTable
              caption="เวลาในการค้นหา (มิลลิวินาที)"
              head={['วิธีค้นหา', 'p50 (ms)', 'p95 (ms)']}
              rows={rows.map((r) => [MODE_NAME[r.mode], r.latency_ms.p50, r.latency_ms.p95])}
            />
          }
        />
        {e2e && (
          <Typography variant="body2">
            ตั้งแต่รับคำถามจนได้คำตอบเต็ม: ปกติ (p50) {(e2e.latency_ms.p50 / 1000).toFixed(1)} วินาที, วันที่ช้า (p95){' '}
            {(e2e.latency_ms.p95 / 1000).toFixed(1)} วินาที
          </Typography>
        )}
      </Section>

      <Section title="อ่านตัวเลขยังไง">
        {GLOSSARY.map(([t, d]) => (
          <Accordion key={t} disableGutters variant="outlined">
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
              <Typography>{t}</Typography>
            </AccordionSummary>
            <AccordionDetails>
              <Typography variant="body2">{d}</Typography>
            </AccordionDetails>
          </Accordion>
        ))}
      </Section>

      <Typography variant="caption" color="text.secondary" component="footer" sx={{ display: 'block', mb: 4 }}>
        ประเมินเมื่อ {new Date(suite.timestamp).toLocaleString('th-TH', { dateStyle: 'long', timeStyle: 'short' })} ด้วยโมเดล embedding{' '}
        {suite.embedding_model}
        {e2e && ` · ผลการตอบแบบครบวงจร (end-to-end) มาจากการสุ่มตัวอย่าง ${e2e.n} คำถามเท่านั้น จึงมีความคลาดเคลื่อนได้มากกว่าผลการค้นหา`}
        {' · '}
        <Link href="https://github.com/Jsep09/nitirag-thai-legal-rag" target="_blank" rel="noopener noreferrer">
          ซอร์สโค้ดบน GitHub
        </Link>
      </Typography>
    </>
  );
}

export default function AccuracyPage() {
  const s = useSuite();
  return (
    <Container maxWidth="md" component="main" sx={{ py: 3 }}>
      <Typography variant="h5" component="h2" gutterBottom>
        แชทบอทตัวนี้แม่นยำแค่ไหน
      </Typography>
      {s.status === 'loading' && <CircularProgress aria-label="กำลังโหลด" />}
      {s.status === 'empty' && <Alert severity="info">ยังไม่มีผลการประเมิน</Alert>}
      {s.status === 'ready' && s.data && <Content suite={s.data} />}
    </Container>
  );
}
