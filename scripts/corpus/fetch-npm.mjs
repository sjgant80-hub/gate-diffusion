// fetch-npm.mjs — crawls the npm registry for REAL published package manifests (the package.json each version ships).
// Seeds: every package name under the given node_modules folders; then breadth-first over their dependencies and
// devDependencies until the target count. One request per package: https://registry.npmjs.org/<name>/latest.
//   node scripts/corpus/fetch-npm.mjs <outDir> <target> <node_modules dir>...
// Writes <outDir>/manifests.jsonl (one registry manifest per line). Data only: nothing fetched is executed.
import fs from 'node:fs';
import path from 'node:path';

const [outDir, targetArg, ...seedDirs] = process.argv.slice(2);
const target = +targetArg || 3000;
const out = path.join(outDir, 'manifests.jsonl');
const done = new Set(), queue = [], seen = new Set();
if (fs.existsSync(out)) for (const l of fs.readFileSync(out, 'utf8').split('\n')) { try { const m = JSON.parse(l); done.add(m.name); seen.add(m.name); for (const d of Object.keys({ ...m.dependencies, ...m.devDependencies })) if (!seen.has(d)) { seen.add(d); queue.push(d); } } catch { /* partial line */ } }
const add = (n) => { if (typeof n === 'string' && n && !seen.has(n)) { seen.add(n); queue.push(n); } };
for (const d of seedDirs) {
  let names = [];
  try { names = fs.readdirSync(d); } catch { continue; }
  for (const n of names) {
    if (n.startsWith('.')) continue;
    if (n.startsWith('@')) { try { for (const s of fs.readdirSync(path.join(d, n))) add(`${n}/${s}`); } catch { /* skip */ } } else add(n);
  }
}
const sink = fs.createWriteStream(out, { flags: 'a' });
let ok = done.size, fail = 0;
async function one(name) {
  try {
    const r = await fetch(`https://registry.npmjs.org/${name.replace('/', '%2f')}/latest`, { headers: { accept: 'application/json' } });
    if (!r.ok) { fail++; return; }
    const m = await r.json();
    const keep = {};
    for (const k of ['name', 'version', 'description', 'license', 'type', 'main', 'module', 'types', 'typings', 'bin', 'scripts', 'engines', 'dependencies', 'devDependencies', 'peerDependencies', 'exports', 'files', 'sideEffects', 'repository', 'keywords']) if (k in m) keep[k] = m[k];
    sink.write(JSON.stringify(keep) + '\n'); ok++;
    for (const d of Object.keys({ ...m.dependencies, ...m.devDependencies })) add(d);
  } catch { fail++; }
}
const C = 12;
while (ok < target && queue.length) {
  const batch = queue.splice(0, C).filter((n) => !done.has(n));
  await Promise.all(batch.map(one));
  if (ok % 120 < C) process.stderr.write(`npm ${ok} ok · ${fail} failed · ${queue.length} queued\n`);
}
sink.end();
console.log(`npm: ${ok} manifests, ${fail} failed`);
