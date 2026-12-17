// mint.mjs — mint from an exported bundle on the command line (CI, a server, a laptop with no browser). The same kernels
// the page runs: the bundle's schema is rebuilt into the gate, its network is loaded, and every structure is judged
// independently before it is written. CPU only; no network connection is used.
//   node scripts/mint.mjs <gate-diffusion-bundle.json> [count] [--seed n] [--steps 8] > minted.jsonl
// Writes one structure per line (JSON structures as themselves, others as JSON strings). Exits 1 if any fails the judge.
import { readFileSync } from 'node:fs';
import { unpack } from '../src/bundle.mjs';
import { buildSpec } from '../src/schema.mjs';
import { loadDenoiser } from '../src/denoiser.mjs';
import { diffuseGrids } from '../src/diffuse.mjs';
import { detokenize } from '../src/grammar.mjs';
import { judge } from '../src/judge.mjs';
import { PROTOCOL } from '../src/protocol.mjs';
import { cpuBackend } from '../vendor/stitch/nn.mjs';

const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(k); return i < 0 ? d : Number(args[i + 1]); };
const file = args[0], count = Math.max(1, Math.min(100000, Number(args[1]) || 16));
if (!file) { console.error('usage: node scripts/mint.mjs <bundle.json> [count] [--seed n] [--steps 8]'); process.exit(2); }
const u = unpack(JSON.parse(readFileSync(file, 'utf8')));
if (u.error) { console.error(`not loaded: ${u.error}`); process.exit(2); }
const b = buildSpec({ kind: u.spec.kind, source: u.spec.source, examples: '', lang: u.spec.lang, oracle: u.spec.oracle });
if (b.error) { console.error(`not loaded: ${b.error}`); process.exit(2); }
const net = loadDenoiser(u.saved);
if (!net || net.cfg.L !== b.machine.L || net.cfg.V !== b.machine.V) { console.error('not loaded: the network does not fit the gate its schema builds'); process.exit(2); }
let seed = opt('--seed', Date.now() % 1e9), bad = 0, made = 0;
const t0 = Date.now();
while (made < count) {
  const n = Math.min(32, count - made), r = await diffuseGrids(cpuBackend, net, b.machine, n, { seed: seed++, steps: opt('--steps', 8), temp: PROTOCOL.temp });
  for (const g of r.grids) {
    const text = detokenize(b.machine, g), v = judge(b.spec, text);
    if (v.verdict !== 'ACCEPT') { bad++; console.error(`judge refused: ${v.findings.join(', ')}`); }
    process.stdout.write((b.spec.kind === 'json' ? text : JSON.stringify(text)) + '\n');
  }
  made += n;
}
console.error(`${made} minted in ${((Date.now() - t0) / 1000).toFixed(1)} s · ${made - bad} passed the independent judge`);
process.exit(bad ? 1 : 0);
