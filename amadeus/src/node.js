import fs from 'fs'; const d = new URL('../data/', import.meta.url);
export const data = Object.fromEntries(['lexicon', 'keiken', 'hanashikata', 'aisatsu', 'kokoro'].map((k) => [k, fs.readFileSync(new URL(k + '.txt', d), 'utf8')]));
