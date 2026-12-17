// record-serve.mjs — the local server the SEALED RUN is made through: it serves the page (127.0.0.1 only) and accepts
// these writes from it: one unit of the run as it finishes (POST /unit/<key> → data/run-units/<key>.json), the
// whole record (POST /record → data/run.json) and each preset's trained network (POST /model/<preset> →
// data/models/<preset>.json), and round 2's units (POST /unit2/<key> → data/run2-units/<key>.json). The page makes these posts only when opened with ?seal=1.
//   node scripts/record-serve.mjs [port]
import { createServer } from 'node:http';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

process.chdir(fileURLToPath(new URL('..', import.meta.url)));   // the repository, wherever this is started from

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.md': 'text/plain; charset=utf-8', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' };
const root = resolve(process.cwd()), port = Number(process.argv[2] || 8818), PRESET = /^\/model\/(package|service|code|dotcube|npm|pyproject|compose|js)$/, UNIT2 = /^\/unit2\/((?:real_(?:npm|pyproject|compose|js)_\d+)|(?:tiny_(?:npm|pyproject|compose|js))|(?:frozen_(?:package|service|code|dotcube)_\d+)|(?:stranger2_(?:healthcheck|build|functions)))$/, UNIT = /^\/unit\/((?:preset_(?:package|service|code|dotcube)_\d+)|(?:stranger_(?:invoice|recipe|sql)))$/;
const body = (req) => new Promise((ok, no) => { const parts = []; req.on('data', (c) => parts.push(c)); req.on('end', () => ok(Buffer.concat(parts).toString('utf8'))); req.on('error', no); });
createServer(async (req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (req.method === 'POST') {
    try {
      const text = await body(req), json = JSON.parse(text);
      if (path === '/record') { await writeFile('data/run.json', JSON.stringify(json, null, 1) + '\n'); console.log(`record written: ${text.length} bytes`); }
      else if (UNIT.test(path)) { await mkdir('data/run-units', { recursive: true }); await writeFile(`data/run-units/${path.match(UNIT)[1]}.json`, JSON.stringify(json, null, 1) + '\n'); console.log(`unit ${path} written`); }
      else if (UNIT2.test(path)) { await mkdir('data/run2-units', { recursive: true }); await writeFile(`data/run2-units/${path.match(UNIT2)[1]}.json`, JSON.stringify(json, null, 1) + '\n'); console.log(`unit ${path} written`); }
      else if (PRESET.test(path)) { await mkdir('data/models', { recursive: true }); await writeFile(`data/models/${path.match(PRESET)[1]}.json`, JSON.stringify(json) + '\n'); console.log(`model ${path} written`); }
      else { res.writeHead(404).end(); return; }
      res.writeHead(200).end('ok');
    } catch (e) { res.writeHead(400).end(String(e.message)); }
    return;
  }
  const file = resolve(root, '.' + (path.endsWith('/') ? path + 'index.html' : path));
  if (file !== root && !file.startsWith(root + sep)) { res.writeHead(403).end(); return; }
  try { const b = await readFile(file); res.writeHead(200, { 'content-type': TYPES[extname(file)] || 'application/octet-stream', 'cache-control': 'no-store' }).end(b); }
  catch { res.writeHead(404).end('not found'); }
}).listen(port, '127.0.0.1', () => console.log(`serving ${root} on http://127.0.0.1:${port}`));
