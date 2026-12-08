import { useState } from 'react';
import {
  Box,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  IconButton,
  Link,
  List,
  ListItemButton,
  ListItemIcon,
  ListItemText,
  Menu,
  MenuItem,
  Typography,
} from '@mui/material';
import AddCommentOutlinedIcon from '@mui/icons-material/AddCommentOutlined';
import GavelIcon from '@mui/icons-material/Gavel';
import QueryStatsIcon from '@mui/icons-material/QueryStats';
import MoreHorizIcon from '@mui/icons-material/MoreHoriz';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutlined';
import GitHubIcon from '@mui/icons-material/GitHub';
import type { Conversation } from '../chat/model';

export const SIDEBAR_WIDTH = 260;
export const GITHUB_URL = 'https://github.com/Jsep09/nitirag-thai-legal-rag';

interface Props {
  conversations: Conversation[];
  activeId: string;
  page: 'chat' | 'accuracy';
  onNewChat: () => void;
  onSelect: (id: string) => void;
  onAccuracy: () => void;
  onDelete: (id: string) => void;
  onClearAll: () => void;
}

export default function SidebarContent({ conversations, activeId, page, onNewChat, onSelect, onAccuracy, onDelete, onClearAll }: Props) {
  const [menu, setMenu] = useState<{ anchor: HTMLElement; conv: Conversation } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<Conversation | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);

  return (
    <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column', bgcolor: (t) => (t.palette.mode === 'dark' ? '#1f1e1d' : '#f0eee6'), overflow: 'hidden' }}>
      <Box sx={{ px: 2, pt: 2, pb: 1 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <GavelIcon color="primary" fontSize="small" aria-hidden="true" />
          <Typography variant="h6" component="h1" sx={{ fontSize: '1.15rem', fontWeight: 600 }}>
            NitiRAG
          </Typography>
        </Box>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
          ถามตอบกฎหมายไทยพร้อมอ้างอิงมาตรา
        </Typography>
      </Box>

      <Box sx={{ px: 1.5, pb: 1 }}>
        <Button fullWidth variant="contained" disableElevation startIcon={<AddCommentOutlinedIcon />} onClick={onNewChat} sx={{ justifyContent: 'flex-start', borderRadius: 2, py: 1 }}>
          แชทใหม่
        </Button>
      </Box>

      <List component="nav" aria-label="เมนูหลัก" sx={{ px: 1, py: 0 }}>
        <ListItemButton selected={page === 'accuracy'} onClick={onAccuracy} sx={{ borderRadius: 2 }} aria-current={page === 'accuracy' ? 'page' : undefined}>
          <ListItemIcon sx={{ minWidth: 36 }}>
            <QueryStatsIcon fontSize="small" />
          </ListItemIcon>
          <ListItemText primary="ความแม่นยำของระบบ" slotProps={{ primary: { variant: 'body2' } }} />
        </ListItemButton>
      </List>

      <Typography variant="overline" color="text.secondary" component="h2" sx={{ px: 2.5, pt: 1.5, lineHeight: 2 }}>
        แชทล่าสุด
      </Typography>
      <List aria-label="แชทล่าสุด" sx={{ px: 1, py: 0, flex: 1, minHeight: 0, overflowY: 'auto' }}>
        {conversations.length === 0 && (
          <Typography variant="body2" color="text.secondary" sx={{ px: 1.5, py: 1 }}>
            ยังไม่มีแชทที่บันทึกไว้
          </Typography>
        )}
        {conversations.map((c) => (
          <Box
            component="li"
            key={c.id}
            sx={{
              position: 'relative',
              listStyle: 'none',
              '& .row-menu': { opacity: { xs: 1, md: 0 } },
              '&:hover .row-menu, &:focus-within .row-menu, & .row-menu.Mui-focusVisible, & .row-menu[aria-expanded="true"]': { opacity: 1 },
            }}
          >
            <ListItemButton
              selected={page === 'chat' && c.id === activeId}
              aria-current={page === 'chat' && c.id === activeId ? 'true' : undefined}
              onClick={() => onSelect(c.id)}
              sx={{ borderRadius: 2, pr: 5, py: 0.75 }}
            >
              <ListItemText primary={c.title} slotProps={{ primary: { variant: 'body2', noWrap: true } }} />
            </ListItemButton>
            <IconButton
              className="row-menu"
              size="small"
              aria-label={`ตัวเลือกของแชท ${c.title}`}
              aria-haspopup="menu"
              onClick={(e) => setMenu({ anchor: e.currentTarget, conv: c })}
              sx={{ position: 'absolute', right: 6, top: '50%', transform: 'translateY(-50%)' }}
            >
              <MoreHorizIcon fontSize="small" />
            </IconButton>
          </Box>
        ))}
      </List>

      <Box sx={{ px: 2, py: 1.5, borderTop: 1, borderColor: 'divider' }}>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
          แชทเก็บไว้ในเบราว์เซอร์นี้เท่านั้น
        </Typography>
        <Button size="small" color="inherit" startIcon={<DeleteOutlineIcon />} onClick={() => setConfirmClear(true)} disabled={conversations.length === 0} sx={{ ml: -0.75, my: 0.5, color: 'text.secondary' }}>
          ล้างประวัติทั้งหมด
        </Button>
        <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 1 }}>
          <Typography variant="caption" color="text.secondary">
            เดโม ไม่ใช่คำปรึกษาทางกฎหมาย
          </Typography>
          <Link href={GITHUB_URL} target="_blank" rel="noopener noreferrer" aria-label="GitHub" color="text.secondary" sx={{ display: 'inline-flex' }}>
            <GitHubIcon fontSize="small" />
          </Link>
        </Box>
      </Box>

      <Menu anchorEl={menu?.anchor} open={!!menu} onClose={() => setMenu(null)}>
        <MenuItem
          onClick={() => {
            setConfirmDelete(menu?.conv ?? null);
            setMenu(null);
          }}
        >
          <ListItemIcon>
            <DeleteOutlineIcon fontSize="small" />
          </ListItemIcon>
          ลบ
        </MenuItem>
      </Menu>

      <Dialog open={!!confirmDelete} onClose={() => setConfirmDelete(null)}>
        <DialogTitle>ลบแชทนี้?</DialogTitle>
        <DialogContent>
          <DialogContentText sx={{ overflowWrap: 'anywhere' }}>“{confirmDelete?.title}” จะถูกลบถาวรจากเบราว์เซอร์นี้</DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirmDelete(null)}>ยกเลิก</Button>
          <Button
            color="error"
            onClick={() => {
              if (confirmDelete) onDelete(confirmDelete.id);
              setConfirmDelete(null);
            }}
          >
            ลบ
          </Button>
        </DialogActions>
      </Dialog>

      <Dialog open={confirmClear} onClose={() => setConfirmClear(false)}>
        <DialogTitle>ล้างประวัติทั้งหมด?</DialogTitle>
        <DialogContent>
          <DialogContentText>แชททั้งหมดที่บันทึกไว้ในเบราว์เซอร์นี้จะถูกลบถาวร</DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirmClear(false)}>ยกเลิก</Button>
          <Button
            color="error"
            onClick={() => {
              setConfirmClear(false);
              onClearAll();
            }}
          >
            ล้างทั้งหมด
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
}
