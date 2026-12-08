import '@testing-library/jest-dom/vitest';
import { beforeEach } from 'vitest';

class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
(globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver ??= RO;

beforeEach(() => {
  try {
    sessionStorage.clear();
  } catch {
    /* ignore */
  }
});

// jsdom has no matchMedia: pretend to be a desktop viewport (tests may override).
function setDesktop(desktop: boolean) {
  window.matchMedia = ((query: string) => ({
    matches: /min-width/.test(query) ? desktop : false,
    media: query,
    onchange: null,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;
}
setDesktop(true);
beforeEach(() => {
  setDesktop(true);
  try {
    localStorage.clear();
  } catch {
    /* ignore */
  }
  window.location.hash = '';
});
