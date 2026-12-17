// fetch-compose.mjs — REAL Docker Compose files from public GitHub repositories (deployment configs). GitHub code search
// (through the gh CLI, at its rate limit) lists compose files that run common server images; each file is fetched raw.
//   node scripts/corpus/fetch-compose.mjs <outDir>
// Writes <outDir>/<n>.yml and <outDir>/sources.jsonl. Data only: nothing fetched is executed.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

const [outDir] = process.argv.slice(2);
const IMAGES = ['postgres', 'redis', 'mysql', 'mongo', 'nginx', 'rabbitmq', 'mariadb', 'elasticsearch', 'grafana', 'prometheus', 'traefik', 'memcached', 'minio', 'adminer', 'zookeeper', 'kafka', 'keycloak', 'mailhog', 'httpd', 'node', 'python', 'wordpress', 'phpmyadmin', 'pgadmin', 'jaeger', 'consul', 'vault', 'influxdb', 'portainer', 'caddy'];
const seen = new Set(), srcPath = path.join(outDir, 'sources.jsonl');
if (fs.existsSync(srcPath)) for (const l of fs.readFileSync(srcPath, 'utf8').split('\n')) { try { seen.add(JSON.parse(l).url); } catch { /* */ } }
let n = seen.size;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
for (const img of IMAGES) {
  for (const fname of ['docker-compose.yml', 'compose.yaml']) {
    for (let page = 1; page <= 3; page++) {
      let res;
      try { res = JSON.parse(execFileSync('gh', ['api', '-X', 'GET', 'search/code', '-f', `q=image: ${img} filename:${fname}`, '-f', 'per_page=100', '-f', `page=${page}`], { encoding: 'utf8', maxBuffer: 64 << 20 })); }
      catch (e) { process.stderr.write(`search ${img} ${fname} p${page}: ${String(e.message).slice(0, 120)}\n`); await sleep(65000); continue; }
      const items = res.items || [];
      await Promise.all(items.map(async (it) => {
        const repo = it.repository && it.repository.full_name, url = `https://raw.githubusercontent.com/${repo}/HEAD/${it.path}`;
        if (!repo || seen.has(url)) return; seen.add(url);
        try { const r = await fetch(url); if (!r.ok) return; const t = await r.text(); if (t.length > 200000) return; const k = n++; fs.writeFileSync(path.join(outDir, `${k}.yml`), t); fs.appendFileSync(srcPath, JSON.stringify({ k, repo, path: it.path, url }) + '\n'); } catch { /* */ }
      }));
      process.stderr.write(`compose ${img} ${fname} p${page}: ${items.length} hits · ${n} files\n`);
      await sleep(7000);
      if (items.length < 100) break;
    }
  }
}
console.log(`compose: ${n} files`);
