// real.mjs — round 2's four presets, built on REAL corpora (scripts/corpus/, data/corpus/<id>.corpus.json): what real
// people wrote, not a generator. Each preset is a schema (the gate) plus the REGULARITIES real data carries that the gate
// does not know: which fields go together, which values belong to which. A minted structure follows a regularity only if
// the network learned it from the data. The rules are written from what each format's own documentation or tooling makes
// true (a compose image's port, a build backend's package, a test runner that must be installed), and sealed before any
// network is trained.
//   npm        a published package.json (registry.npmjs.org)
//   pyproject  the [build-system] and [project] tables of a pyproject.toml (top PyPI projects' repositories)
//   compose    one service of a docker-compose file (public GitHub repositories)
//   js         a single-return JavaScript function (npm packages, permissive licences only), a jsfn schema
//   REAL                      the presets: { id, title, kind, rules(text) → [followed, applicable] }
//   realRuleRate(id, texts)   the share of applicable regularities the texts follow (null when none applied)
//   corpusExamples(doc, kind) the corpus's examples as the text buildSpec reads (one per line for JSON, blank lines for js)
// Pure: no I/O.
import { functionWords, parseFunction } from './jsfn.mjs';

const parse = (t) => { try { const v = JSON.parse(t); return v && typeof v === 'object' && !Array.isArray(v) ? v : null; } catch { return null; } };
const score = (r) => [r.filter(Boolean).length, r.length];

// ---- npm package.json -----------------------------------------------------------------------------------------------------
// R1 a test command that starts with a test runner has that runner among the devDependencies (npm runs it from there)
// R2 the type declarations sit beside the entry point (the same folder): main lib/index.js ↔ types lib/index.d.ts
export const RUNNERS = Object.freeze(['mocha', 'vitest', 'tape', 'jest', 'tap']);
const dir = (p) => { const s = String(p).replace(/^\.\//, ''); const k = s.lastIndexOf('/'); return k < 0 ? '' : s.slice(0, k); };
export function rulesNpm(text) {
  const o = parse(text); if (!o) return [0, 0];
  const r = [], test = o.scripts && typeof o.scripts.test === 'string' ? o.scripts.test.split(' ')[0] : null, dev = o.devDependencies && typeof o.devDependencies === 'object' ? o.devDependencies : {};
  if (test && RUNNERS.includes(test)) r.push(test in dev);
  if (typeof o.main === 'string' && typeof o.types === 'string') r.push(dir(o.main) === dir(o.types));
  return score(r);
}

// ---- pyproject.toml ---------------------------------------------------------------------------------------------------------
// R1 the build backend's own package is in build-system.requires (the build front end installs only what requires lists)
// R2 the version is declared exactly once: written in [project], or listed in dynamic (PEP 621)
export const BACKEND_PACKAGE = Object.freeze({ 'setuptools.build_meta': 'setuptools', 'hatchling.build': 'hatchling', 'flit_core.buildapi': 'flit-core', 'poetry.core.masonry.api': 'poetry-core', uv_build: 'uv-build', maturin: 'maturin', 'pdm.backend': 'pdm-backend', 'scikit_build_core.build': 'scikit-build-core', mesonpy: 'meson-python' });
const pkgOf = (req) => String(req).toLowerCase().replace(/_/g, '-').match(/^[a-z0-9.-]+/)?.[0] || '';
export function rulesPyproject(text) {
  const o = parse(text); if (!o) return [0, 0];
  const bs = o['build-system'] || {}, p = o.project || {}, r = [], want = BACKEND_PACKAGE[bs['build-backend']];
  if (want && Array.isArray(bs.requires)) r.push(bs.requires.some((x) => pkgOf(x) === want));
  if (p && typeof p === 'object') r.push(('version' in p) !== (Array.isArray(p.dynamic) && p.dynamic.includes('version')));
  return score(r);
}

// ---- docker compose service -----------------------------------------------------------------------------------------------------
// From each official image's own documentation: the port it listens on inside the container, the environment variables it
// reads, and where it keeps its data.
// R1 the container side of the first port mapping is a port the image listens on
// R2 every environment variable with an image's prefix belongs to this service's image
// R3 a volume mounted at an image's data path belongs to this service's image
export const IMAGE_PORTS = Object.freeze({ postgres: [5432], redis: [6379], mysql: [3306, 33060], mariadb: [3306], mongo: [27017], nginx: [80, 443], rabbitmq: [5672, 15672], elasticsearch: [9200, 9300], grafana: [3000], prometheus: [9090], traefik: [80, 443, 8080], memcached: [11211], minio: [9000, 9001], adminer: [8080], zookeeper: [2181, 2888, 3888], mailhog: [1025, 8025], httpd: [80, 443], wordpress: [80], phpmyadmin: [80], influxdb: [8086], consul: [8500, 8600], vault: [8200], caddy: [80, 443, 2019], 'mongo-express': [8081], kibana: [5601], jaeger: [16686, 6831, 14268], portainer: [9000, 9443], keycloak: [8080, 8443], mailpit: [1025, 8025], localstack: [4566], logstash: [5044, 9600], registry: [5000], nextcloud: [80], gitea: [3000, 22], 'redis-commander': [8081] });
export const ENV_PREFIX = Object.freeze([['POSTGRES_', ['postgres']], ['PGDATA', ['postgres']], ['MYSQL_', ['mysql', 'mariadb']], ['MARIADB_', ['mariadb']], ['MONGO_INITDB_', ['mongo']], ['ME_CONFIG_', ['mongo-express']], ['RABBITMQ_', ['rabbitmq']], ['MINIO_', ['minio']], ['GF_', ['grafana']], ['KEYCLOAK_', ['keycloak']], ['KC_', ['keycloak']], ['WORDPRESS_', ['wordpress']], ['PMA_', ['phpmyadmin']], ['ZOO_', ['zookeeper']], ['ELASTIC_', ['elasticsearch', 'kibana']], ['ELASTICSEARCH_', ['kibana', 'elasticsearch']], ['INFLUXDB_', ['influxdb']], ['DOCKER_INFLUXDB_', ['influxdb']], ['ADMINER_', ['adminer']], ['REDIS_', ['redis', 'redis-commander']], ['MP_', ['mailpit']]]);
export const PATH_IMAGE = Object.freeze({ '/var/lib/postgresql/data': ['postgres'], '/var/lib/mysql': ['mysql', 'mariadb'], '/data/db': ['mongo'], '/var/lib/rabbitmq': ['rabbitmq'], '/usr/share/elasticsearch/data': ['elasticsearch'], '/var/lib/grafana': ['grafana'], '/prometheus': ['prometheus'], '/etc/prometheus/prometheus.yml': ['prometheus'], '/var/lib/influxdb': ['influxdb'], '/var/lib/influxdb2': ['influxdb'], '/bitnami': [], '/var/www/html': ['wordpress', 'httpd', 'nextcloud', 'phpmyadmin'], '/usr/share/nginx/html': ['nginx'], '/etc/nginx/nginx.conf': ['nginx'], '/etc/nginx/conf.d': ['nginx'], '/etc/nginx/conf.d/default.conf': ['nginx'], '/usr/local/apache2/htdocs': ['httpd'], '/var/run/docker.sock': ['traefik', 'portainer', 'registry', 'localstack', 'caddy'], '/etc/traefik/traefik.yml': ['traefik'], '/data': ['redis', 'minio', 'caddy', 'portainer'], '/var/lib/registry': ['registry'], '/etc/caddy/Caddyfile': ['caddy'], '/etc/mosquitto': [], '/var/lib/postgresql': ['postgres'] });
const imageName = (s) => String(s).split(':')[0];
export function rulesCompose(text) {
  const o = parse(text); if (!o || typeof o.image !== 'string') return [0, 0];
  const img = imageName(o.image), r = [];
  if (IMAGE_PORTS[img] && Array.isArray(o.ports) && o.ports.length) r.push(IMAGE_PORTS[img].includes(Number(String(o.ports[0]).split(':')[1])));
  if (Array.isArray(o.environment)) for (const k of o.environment) { const hit = ENV_PREFIX.find(([p]) => String(k).startsWith(p)); if (hit) r.push(hit[1].includes(img)); }
  if (Array.isArray(o.volumes)) for (const v of o.volumes) { const p = String(v).slice(String(v).indexOf(':') + 1), owners = PATH_IMAGE[p]; if (owners && owners.length) r.push(owners.includes(img)); }
  return score(r);
}

// ---- JavaScript functions ------------------------------------------------------------------------------------------------------
// R1 every parameter is read in the body (a parameter that is never read is dead)
// R2 `typeof x` is compared with a name typeof can return
// R3 `new` constructs a capitalised name (a constructor, by JavaScript's own convention)
export const TYPEOF_NAMES = Object.freeze(['undefined', 'object', 'boolean', 'number', 'string', 'function', 'symbol', 'bigint']);
export function rulesJs(text) {
  const w = functionWords(text); if (!w) return [0, 0];
  const r = [];
  if (w.params.length) r.push(w.params.every((p) => w.reads.includes(p)));
  const f = parseFunction(text), terms = [];
  const walkI = (t) => terms.push(t), walk = (t) => { terms.push(t); if (t.a.k === '(') t.a.e.ts.forEach(walkI); for (const s of t.suf || []) if (s.k === '()') s.args.forEach(walkI); };
  f.e.ts.forEach(walk);
  // typeof compared with a string, at the top level of the body: typeof a === 'x'
  f.e.ts.forEach((t, i) => { const nx = f.e.ts[i + 1], op = f.e.ops[i]; if (t.pre === 'typeof ' && nx && /^(===|!==|==|!=)$/.test(op) && nx.a.k === 's' && !nx.pre) r.push(TYPEOF_NAMES.includes(nx.a.v)); });
  for (const t of terms) if (t.pre === 'new ' && t.a.k === 'i') r.push(/^[A-Z]/.test(t.a.v));
  return score(r);
}

export const REAL = Object.freeze({
  npm: { id: 'npm', title: 'package.json (npm)', kind: 'json', rules: rulesNpm },
  pyproject: { id: 'pyproject', title: 'pyproject.toml (PyPI)', kind: 'json', rules: rulesPyproject },
  compose: { id: 'compose', title: 'docker-compose service', kind: 'json', rules: rulesCompose },
  js: { id: 'js', title: 'JavaScript function', kind: 'jsfn', rules: rulesJs },
});
export function realRuleRate(id, texts) {
  const p = REAL[id]; if (!p || !Array.isArray(texts)) return null;
  let ok = 0, all = 0; for (const t of texts) { const [a, b] = p.rules(t); ok += a; all += b; }
  return all ? ok / all : null;
}
export function corpusExamples(list, kind) { return Array.isArray(list) ? list.join(kind === 'json' ? '\n' : '\n\n') : ''; }
