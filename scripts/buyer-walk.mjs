// buyer-walk.mjs — the simulated prospective-client walk: six buyer personas read the built page cold (its visible text,
// every expander opened, and the list of controls) and say what is missing for them. Played by a LOCAL model through
// Ollama on this machine (nothing is sent anywhere). Writes data/buyer-walk.json; every point is then checked by hand
// against the page and marked answered or fixed. The model is named on the command line (or WALK_MODEL), never in the record.
//   node scripts/buyer-walk.mjs <local model>      (WALK_OUT=data/buyer-walk-2.json for round 2's page; WALK_CHARS how much text)
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { request } from 'node:http';

const model = process.argv[2] || process.env.WALK_MODEL, OUT = process.env.WALK_OUT || 'data/buyer-walk.json', CHARS = Number(process.env.WALK_CHARS || 11000);
if (!model) { console.error('name the local model: node scripts/buyer-walk.mjs <model>'); process.exit(2); }
const html = readFileSync('index.html', 'utf8');
const body = html.slice(html.indexOf('<body>'), html.indexOf('<script type="module">'));
const text = body.replace(/<svg[\s\S]*?<\/svg>/g, ' ').replace(/<(script|style)[\s\S]*?<\/\1>/g, ' ').replace(/<\/(p|h[1-6]|li|tr|div|summary|pre)>/g, '\n').replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/[ \t]+/g, ' ').replace(/\n\s*\n+/g, '\n').trim();
const controls = [...body.matchAll(/<(button|select|input|textarea)\b[^>]*?(?:id="([^"]+)")?[^>]*>([^<]*)/g)].map((m) => `${m[1]}#${m[2] || '?'} ${m[3].trim()}`.trim());
const PERSONAS = [
  ['CEO', 'the chief executive of a 400-person software company, deciding whether this is worth a pilot'],
  ['CFO', 'the finance director, who wants the cost case, what it replaces and what it costs to run'],
  ['COO', 'the operations lead, who wants to know how a team rolls it out and what changes day to day'],
  ['CTO/CISO', 'the technology and security lead, who wants architecture, data handling, failure modes and proof'],
  ['Team lead', 'a non-technical team lead who must use it on the team\'s own data this afternoon'],
  ['Developer', 'a developer who will put a schema in, train it, export it and run it in CI'],
];
const ask = async (persona, brief) => {
  const prompt = `You are ${brief}. You have opened this product page cold. Its full visible text (all expanders open) and its controls follow.\n\nCONTROLS:\n${controls.join('\n')}\n\nPAGE TEXT:\n${text.slice(0, CHARS)}\n\nAs ${persona}, list the 3 to 6 most important things you still need that the page does NOT already answer, or that confuse you. Be concrete. If the page already answers something, do not list it. Reply as a JSON array of short strings and nothing else.`;
  // node:http with no header timeout: a busy machine can take minutes to read the page before it writes a word
  const out = await new Promise((ok, no) => {
    const req = request({ host: '127.0.0.1', port: 11434, path: '/api/generate', method: 'POST', headers: { 'content-type': 'application/json' } }, (res) => {
      let text = '', buf = '';
      res.on('data', (c) => { buf += c.toString('utf8'); let k; while ((k = buf.indexOf('\n')) >= 0) { const line = buf.slice(0, k); buf = buf.slice(k + 1); if (line.trim()) text += JSON.parse(line).response || ''; } });
      res.on('end', () => ok(text)); res.on('error', no);
    });
    req.on('error', no); req.end(JSON.stringify({ model, prompt, stream: true, options: { temperature: 0.2, num_ctx: 8192 } }));
  });
  try { return JSON.parse(out.slice(out.indexOf('['), out.lastIndexOf(']') + 1)); } catch { return [out.trim()]; }
};
// resumable: personas already walked (data/buyer-walk.json) are kept
const prior = existsSync(OUT) ? JSON.parse(readFileSync(OUT, 'utf8')).results : [];
const results = prior.filter((r) => PERSONAS.some(([p]) => p === r.persona));
const save = () => writeFileSync(OUT, JSON.stringify({ model: 'a local model via Ollama on the builder\'s machine', at: new Date().toISOString(), words: text.split(/\s+/).length, controls: controls.length, results }, null, 1) + '\n');
for (const [p, brief] of PERSONAS) {
  if (results.some((r) => r.persona === p)) continue;
  const t = Date.now(); const points = await ask(p, brief); results.push({ persona: p, points }); save(); console.log(`${p} (${((Date.now() - t) / 1000).toFixed(0)} s):`); for (const x of points) console.log('  - ' + x); }
save();
console.log(`${OUT} written`);
