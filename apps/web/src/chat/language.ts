export type Lang = 'th' | 'en';

const isThai = (ch: string) => ch >= '฀' && ch <= '๿';
const isLatin = (ch: string) => /\p{L}/u.test(ch);

/** Mirrors rag-core detect_language: Thai characters >= 20% of letters -> 'th', else 'en'. */
export function detectLanguage(text: string): Lang {
  let letters = 0;
  let thai = 0;
  for (const ch of text) {
    if (isThai(ch)) {
      letters++;
      thai++;
    } else if (isLatin(ch)) letters++;
  }
  if (letters === 0) return 'en';
  return thai / letters >= 0.2 ? 'th' : 'en';
}
