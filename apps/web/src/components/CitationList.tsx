import { Accordion, AccordionDetails, AccordionSummary, Box, Typography } from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import type { Citation } from '../api';

export default function CitationList({ citations }: { citations: Citation[] }) {
  if (!citations.length) return null;
  return (
    <Box component="section" aria-label="มาตราที่อ้างอิง" sx={{ mt: 2 }}>
      <Typography variant="subtitle2" component="h3" gutterBottom>
        มาตราที่อ้างอิง
      </Typography>
      {citations.map((c, i) => (
        <Accordion key={`${c.law}-${c.section}-${i}`} disableGutters variant="outlined">
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Typography component="span" color="text.secondary" sx={{ mr: 1 }}>
              {c.law}
            </Typography>
            <Typography component="strong" sx={{ fontWeight: 600 }}>
              มาตรา {c.section}
            </Typography>
          </AccordionSummary>
          <AccordionDetails>
            <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap' }}>
              {c.text}
            </Typography>
          </AccordionDetails>
        </Accordion>
      ))}
    </Box>
  );
}
