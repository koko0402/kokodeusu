// 1つのHTMLにまとめる：node build.mjs → dist/index.html（通信なしで動く）
import fs from 'fs'; import { Mind } from './src/mind.js'; import { data } from './src/node.js'; import { Rng } from './src/lif.js';
const here = (p) => new URL(p, import.meta.url), read = (p) => fs.readFileSync(here(p), 'utf8');
const SEED = 7, m = new Mind(data, { seed: SEED, now: Date.parse('2027-01-02T00:00:00+09:00') }); m.grow(2); for (let i = 0; i < 300; i++) { m.tick(3000, 0); m.think(); } m.mem.rest(0.1); m.want = []; m.ask = [];   // 渡す前に、ひとりで300回考えさせておく
const S = m.st, n = S.m, r = new Rng(4), P = Array.from({ length: n }, () => [r.normal(), r.normal()]), N = [];   // 図の位置：結びつきの強い言葉どうしを近くに置く
for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) if (a !== b && S.W[a * S.cap + b] > 0.15) N.push([a, b, S.W[a * S.cap + b]]);
for (let t = 0; t < 500; t++) {
  const F = P.map(([x, y]) => [-0.05 * x, -0.05 * y]), h = 0.12 * (1 - t / 500) + 0.005;
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) { const dx = P[a][0] - P[b][0], dy = P[a][1] - P[b][1], d = 0.03 / (dx * dx + dy * dy + 0.004); F[a][0] += dx * d; F[a][1] += dy * d; F[b][0] -= dx * d; F[b][1] -= dy * d; }
  for (const [a, b, w] of N) { const dx = P[b][0] - P[a][0], dy = P[b][1] - P[a][1]; F[a][0] += 0.25 * w * dx; F[a][1] += 0.25 * w * dy; F[b][0] -= 0.25 * w * dx; F[b][1] -= 0.25 * w * dy; }
  P.forEach((p, i) => { const l = Math.hypot(...F[i]) || 1, s = Math.min(l, 1) / l; p[0] += h * F[i][0] * s; p[1] += h * F[i][1] * s; });
}
const R = P.map((p) => Math.hypot(...p)).sort((a, b) => a - b)[Math.floor(n * 0.97)], pos = P.map(([x, y]) => { const l = Math.hypot(x, y), k = Math.min(1, R / l) / R; return [+(x * k).toFixed(3), +(y * k).toFixed(3)]; });
const mods = ['src/lif', 'src/parse', 'src/stream', 'src/rules', 'src/seek', 'src/memory', 'src/grammar', 'src/will', 'src/mind', 'app/host']; let js = 'const M = {};\n';
for (const f of mods) {
  let s = read(f + '.js'); const out = [];
  s = s.replace(/^import \{(.+?)\} from '.*?(\w+)\.js';$/gm, (_, a, b) => `const {${a}} = M.${b};`).replace(/^export \{(.+?)\};$/gm, (_, a) => { out.push(...a.split(',').map((x) => x.trim())); return ''; });
  s = s.replace(/^export (const|class|function) (.+)$/gm, (_, k, rest) => { if (k === 'const') { const head = rest.match(/^\w+(?= =)/)[0]; out.push(head); let d = 0, q = null; for (let i = 0; i < rest.length; i++) { const c = rest[i]; if (q) { if (c === q) q = null; } else if (c === "'" ) q = c; else if ('([{'.includes(c)) d++; else if (')]}'.includes(c)) d--; else if (c === ';') break; else if (c === ',' && !d) { const z = rest.slice(i).match(/^, (\w+) =(?!=)/); if (z) out.push(z[1]); } } } else out.push(rest.match(/^\w+/)[0]); return `${k} ${rest}`; });
  js += `\n// ===== ${f}.js =====\nM.${f.split('/')[1]} = (() => {\n${s}\nreturn { ${[...new Set(out)].join(', ')} };\n})();\n`;
}
const safe = (o) => JSON.stringify(o).replace(/</g, '\\u003c'), born = JSON.stringify(m.save());
const html = read('app/index.html').replace('/*BRAIN*/', () => js.replace(/<\/script/g, '<\\/script')).replace('"DATA"', () => safe({ data, born, pos })).replace('/*UI*/', () => read('app/ui.js'));
fs.mkdirSync(here('dist'), { recursive: true }); fs.writeFileSync(here('dist/index.html'), html); console.log('dist/index.html', Math.round(html.length / 1024) + 'KB', '概念', n, '記憶', m.mem.eps.length);
