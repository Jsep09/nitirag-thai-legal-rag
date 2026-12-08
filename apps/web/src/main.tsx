import { StrictMode, useMemo } from 'react';
import { createRoot } from 'react-dom/client';
import { CssBaseline, ThemeProvider, createTheme, useMediaQuery } from '@mui/material';
import App from './App';

function Root() {
  const dark = useMediaQuery('(prefers-color-scheme: dark)');
  const theme = useMemo(
    () =>
      createTheme({
        palette: dark
          ? { mode: 'dark', primary: { main: '#d97757' }, background: { default: '#262624', paper: '#30302e' } }
          : { mode: 'light', primary: { main: '#c15f3c' }, background: { default: '#faf9f5', paper: '#ffffff' } },
        shape: { borderRadius: 12 },
        typography: {
          fontFamily: "'IBM Plex Sans Thai', 'Noto Sans Thai', system-ui, -apple-system, 'Segoe UI', sans-serif",
        },
      }),
    [dark],
  );
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <App />
    </ThemeProvider>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Root />
  </StrictMode>,
);
