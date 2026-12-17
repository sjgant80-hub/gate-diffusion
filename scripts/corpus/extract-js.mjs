// extract-js.mjs — REAL small JavaScript functions from published npm packages: every `function name(params) { return
// <expression>; }` in the .js/.cjs/.mjs files of the given node_modules folders whose expression fits src/jsfn.mjs's
// bounded grammar, written the canonical way. Only packages under a permissive licence are read (MIT, ISC, BSD, Apache-2.0,
// 0BSD, BlueOak, Unlicense, CC0); each function keeps its package, version and licence.
//   node scripts/corpus/extract-js.mjs <out.jsonl> <node_modules dir>...
import fs from 'node:fs';
import path from 'node:path';
import { canonicalFunction } from '../../src/jsfn.mjs';

const [out, ...dirs] = process.argv.slice(2);
const OK_LICENCE = /^(\(?\s*)?(MIT|ISC|BSD-2-Clause|BSD-3-Clause|Apache-2\.0|0BSD|BlueOak-1\.0\.0|Unlicense|CC0-1\.0)(\s*(OR|AND)\s*(MIT|ISC|Apache-2\.0|BSD-3-Clause|CC0-1\.0)\)?)?$/;
const RE = /function\s+([A-Za-z_$][\w$]*)\s*\(([^()]{0,80})\)\s*\{\s*return\s+([^;{}\n]{1,160});?\s*\}/g;
const seen = new Set(), rows = [], pkgs = new Map();
function walk(dir, pkg, depth) {
  let ents; try { ents = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
  for (const e of ents) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) {
      if (e.name === 'node_modules' || e.name.startsWith('.') || depth > 6) continue;
      walk(p, pkg, depth + 1);
    } else if (/\.(c|m)?js$/.test(e.name) && !/\.min\.js$/.test(e.name)) {
      let text; try { const st = fs.statSync(p); if (st.size > 600000) continue; text = fs.readFileSync(p, 'utf8'); } catch { continue; }
      for (const m of text.matchAll(RE)) {
        const c = canonicalFunction(m[0]); if (!c || seen.has(c)) continue;
        seen.add(c); rows.push({ text: c, pkg: pkg.name, version: pkg.version, license: pkg.license, file: path.relative(pkg.dir, p).replace(/\\/g, '/') });
      }
    }
  }
}
function packages(nm) {
  let ents; try { ents = fs.readdirSync(nm); } catch { return []; }
  const out = [];
  for (const n of ents) {
    if (n.startsWith('.')) continue;
    const ds = n.startsWith('@') ? (() => { try { return fs.readdirSync(path.join(nm, n)).map((s) => path.join(nm, n, s)); } catch { return []; } })() : [path.join(nm, n)];
    for (const d of ds) { out.push(d); out.push(...packages(path.join(d, 'node_modules'))); }
  }
  return out;
}
for (const nm of dirs) for (const d of packages(nm)) {
  let pj; try { pj = JSON.parse(fs.readFileSync(path.join(d, 'package.json'), 'utf8')); } catch { continue; }
  const lic = typeof pj.license === 'string' ? pj.license : '';
  const key = `${pj.name}@${pj.version}`; if (pkgs.has(key)) continue;
  pkgs.set(key, OK_LICENCE.test(lic.trim()));
  if (!OK_LICENCE.test(lic.trim())) continue;
  walk(d, { name: pj.name, version: pj.version, license: lic, dir: d }, 0);
}
fs.writeFileSync(out, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
console.log(`js: ${rows.length} distinct functions from ${[...pkgs.values()].filter(Boolean).length} permissively licensed packages (${pkgs.size} read)`);
