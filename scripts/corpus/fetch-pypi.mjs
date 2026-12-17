// fetch-pypi.mjs — REAL pyproject.toml files of real PyPI projects. The project list is the most-downloaded PyPI packages
// (hugovk's top-pypi-packages); for each, PyPI's JSON API names its source repository, and the pyproject.toml at that
// repository's default branch is fetched raw from GitHub.
//   node scripts/corpus/fetch-pypi.mjs <outDir> <how many projects to try>
// Writes <outDir>/<project>.toml and <outDir>/sources.jsonl. Data only: nothing fetched is executed.
import fs from 'node:fs';
import path from 'node:path';

const [outDir, nArg] = process.argv.slice(2);
const N = +nArg || 2500;
const list = await (await fetch('https://hugovk.github.io/top-pypi-packages/top-pypi-packages-30-days.min.json')).json();
const names = list.rows.slice(0, N).map((r) => r.project);
const src = fs.createWriteStream(path.join(outDir, 'sources.jsonl'), { flags: 'a' });
let ok = 0, miss = 0;
const gh = (u) => { const m = String(u || '').match(/github\.com\/([\w.-]+)\/([\w.-]+?)(?:\.git)?(?:[/#?]|$)/i); return m ? `${m[1]}/${m[2]}` : null; };
async function one(name) {
  const file = path.join(outDir, name.replace(/[^\w.-]/g, '_') + '.toml');
  if (fs.existsSync(file)) { ok++; return; }
  try {
    const r = await fetch(`https://pypi.org/pypi/${name}/json`); if (!r.ok) { miss++; return; }
    const info = (await r.json()).info || {};
    const urls = [info.home_page, info.project_url, ...Object.values(info.project_urls || {})];
    const repo = urls.map(gh).find(Boolean); if (!repo) { miss++; return; }
    const t = await fetch(`https://raw.githubusercontent.com/${repo}/HEAD/pyproject.toml`); if (!t.ok) { miss++; return; }
    const text = await t.text(); if (!/\[project\]|\[tool\.poetry\]/.test(text)) { miss++; return; }
    fs.writeFileSync(file, text); src.write(JSON.stringify({ project: name, repo }) + '\n'); ok++;
  } catch { miss++; }
}
for (let i = 0; i < names.length; i += 10) {
  await Promise.all(names.slice(i, i + 10).map(one));
  if (i % 200 === 0) process.stderr.write(`pypi ${i}/${names.length} · ${ok} pyproject files · ${miss} without\n`);
}
src.end();
console.log(`pypi: ${ok} pyproject.toml files, ${miss} projects without one`);
