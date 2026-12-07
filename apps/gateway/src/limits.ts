/**
 * In-memory abuse/cost controls.
 *
 * NOTE: all state here lives in this process. It resets on every redeploy/restart and is NOT shared
 * between instances. TODO: move to a Redis-backed store before running more than one gateway instance.
 */
export interface Limits {
  /** Count one request. Returns a rejection reason or null if admitted. */
  admit(ip: string): "ip" | "global" | null;
  /** Try to take a stream slot for this IP; returns a release function or null if at the cap. */
  openStream(ip: string): (() => void) | null;
}

export function createLimits(opts: {
  dailyPerIp: number;
  globalDaily: number;
  maxStreamsPerIp: number;
  now?: () => number;
}): Limits {
  const now = opts.now ?? Date.now;
  const day = () => Math.floor(now() / 86_400_000); // UTC day number
  let currentDay = day();
  let globalCount = 0;
  const perIp = new Map<string, number>();
  const streams = new Map<string, number>();

  const rollover = () => {
    const d = day();
    if (d !== currentDay) {
      currentDay = d;
      globalCount = 0;
      perIp.clear();
    }
  };

  return {
    admit(ip) {
      rollover();
      if (globalCount >= opts.globalDaily) return "global";
      const n = perIp.get(ip) ?? 0;
      if (n >= opts.dailyPerIp) return "ip";
      perIp.set(ip, n + 1);
      globalCount++;
      return null;
    },
    openStream(ip) {
      const n = streams.get(ip) ?? 0;
      if (n >= opts.maxStreamsPerIp) return null;
      streams.set(ip, n + 1);
      let released = false;
      return () => {
        if (released) return;
        released = true;
        const c = (streams.get(ip) ?? 1) - 1;
        if (c <= 0) streams.delete(ip);
        else streams.set(ip, c);
      };
    },
  };
}
