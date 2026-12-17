// judge.mjs — the VERIFIER, forked from femto-cube's centre gate (src/gate.mjs there). Rule (Gary W. Floyd, ThunderStruck
// Service LLC — DSI / NEXUS): the maker is never the verifier; any finding refuses. The diffusion model and the grammar
// automaton MAKE a structure; this file CHECKS the finished text with code that shares nothing with them: a JSON Schema
// walker over the parsed value, a backtracking template matcher plus the JavaScript engine's own parser, a dot-cube reader,
// and for package manifests femto-cube's exact config validator (vendored byte for byte).
// Pure and total: never throws. judge(spec, text) → { verdict: 'ACCEPT' | 'REJECT', findings: [...] }
import { validate } from '../vendor/femto/validate.mjs';
import { parseTemplate, dotcubeCells, cellValue, RESERVED } from './schema.mjs';

const isObj = (x) => typeof x === 'object' && x !== null && !Array.isArray(x);

// checkJson(schema, value) → findings (empty when the value is one the schema allows)
export function checkJson(s, v, path = '$', out = []) {
  if (!isObj(s)) { out.push(`${path}: no schema`); return out; }
  if ('const' in s) { if (JSON.stringify(s.const) !== JSON.stringify(v)) out.push(`${path}: not the constant`); return out; }
  if (Array.isArray(s.enum)) { if (!s.enum.some((e) => JSON.stringify(e) === JSON.stringify(v))) out.push(`${path}: not in the enum`); return out; }
  if (Array.isArray(s.anyOf)) { if (!s.anyOf.some((x) => checkJson(x, v, path).length === 0)) out.push(`${path}: matches no anyOf branch`); return out; }
  const types = Array.isArray(s.type) ? s.type : [s.type];
  if (types.length > 1) { if (!types.some((t) => checkJson({ ...s, type: t }, v, path).length === 0)) out.push(`${path}: matches none of its types`); return out; }
  const t = types[0];
  if (t === 'string') {
    if (typeof v !== 'string') { out.push(`${path}: not a string`); return out; }
    const n = Array.from(v).length;
    if (Number.isInteger(s.minLength) && n < s.minLength) out.push(`${path}: shorter than minLength`);
    if (Number.isInteger(s.maxLength) && n > s.maxLength) out.push(`${path}: longer than maxLength`);
    if (typeof s.pattern === 'string') { let re = null; try { re = new RegExp(s.pattern, 'u'); } catch { out.push(`${path}: unreadable pattern`); } if (re && !re.test(v)) out.push(`${path}: does not match the pattern`); }
  } else if (t === 'integer' || t === 'number') {
    if (typeof v !== 'number' || !Number.isFinite(v) || (t === 'integer' && !Number.isInteger(v))) { out.push(`${path}: not ${t === 'integer' ? 'an integer' : 'a number'}`); return out; }
    if (Number.isFinite(s.minimum) && v < s.minimum) out.push(`${path}: below minimum`);
    if (Number.isFinite(s.maximum) && v > s.maximum) out.push(`${path}: above maximum`);
    if (Number.isFinite(s.multipleOf) && !Number.isInteger(Number((v / s.multipleOf).toFixed(9)))) out.push(`${path}: not a multiple of ${s.multipleOf}`);
  } else if (t === 'boolean') { if (typeof v !== 'boolean') out.push(`${path}: not a boolean`); }
  else if (t === 'null') { if (v !== null) out.push(`${path}: not null`); }
  else if (t === 'array') {
    if (!Array.isArray(v)) { out.push(`${path}: not an array`); return out; }
    if (Number.isInteger(s.minItems) && v.length < s.minItems) out.push(`${path}: fewer than minItems`);
    if (Number.isInteger(s.maxItems) && v.length > s.maxItems) out.push(`${path}: more than maxItems`);
    v.forEach((x, i) => checkJson(s.items || { type: 'string' }, x, `${path}[${i}]`, out));
  } else if (t === 'object') {
    if (!isObj(v)) { out.push(`${path}: not an object`); return out; }
    const props = isObj(s.properties) ? s.properties : {};
    for (const r of Array.isArray(s.required) ? s.required : []) if (!(r in v)) out.push(`${path}: missing ${r}`);
    for (const k of Object.keys(v)) { if (k in props) checkJson(props[k], v[k], `${path}.${k}`, out); else out.push(`${path}: unexpected key ${k}`); }
  } else out.push(`${path}: unknown type`);
  return out;
}

// matchTemplate(template, text) → true when the text is the template with every hole filled by a value that hole allows.
// A memoised backtracking search over every way to split the text: it never relies on the automaton's own reading.
const IDENT = /^[a-z][A-Za-z0-9]*$/;
export function matchTemplate(template, text) {
  let parts; try { parts = parseTemplate(String(template)); } catch { return false; }
  if (typeof text !== 'string') return false;
  const okIdent = (w, min, max) => IDENT.test(w) && w.length >= min && w.length <= max && !RESERVED.includes(w);
  const okHole = (h, w) => {
    if (h.type === 'ident') return okIdent(w, h.min, h.max);
    if (h.type === 'idents') { if (w === '') return h.min === 0; const xs = w.split(', '); return xs.length >= h.min && xs.length <= h.max && xs.every((x) => okIdent(x, 1, h.len)); }
    if (h.type === 'int') return /^-?(0|[1-9]\d*)$/.test(w) && w !== '-0' && +w >= h.min && +w <= h.max;
    if (h.type === 'one') return h.values.includes(w);
    return /^[a-z ]*$/.test(w) && w.length >= h.min && w.length <= h.max;   // 'text', the last kind parseTemplate makes
  };
  const memo = new Map();
  const go = (i, pos) => {
    if (i === parts.length) return pos === text.length;
    const key = `${i}:${pos}`;
    if (memo.has(key)) return memo.get(key);
    let r = false; const p = parts[i];
    if (p.lit !== undefined) r = text.startsWith(p.lit, pos) && go(i + 1, pos + p.lit.length);
    else for (let end = pos; end <= text.length && !r; end++) if (okHole(p.hole, text.slice(pos, end))) r = go(i + 1, end);
    memo.set(key, r); return r;
  };
  return go(0, 0);
}
// parsesAsJs(text) → true when the JavaScript engine itself accepts the text as a function body
export function parsesAsJs(text) { try { new Function(String(text)); return true; } catch { return false; } }   // eslint-disable-line no-new-func

// readDotcube(vocab, text) → findings: the text read back cell by cell against the vocabulary
export function readDotcube(vocab, text) {
  let cl; try { cl = dotcubeCells(vocab); } catch (e) { return ['unreadable vocabulary']; }
  if (typeof text !== 'string') return ['not text'];
  const lines = text.split('\n'), out = [];
  if (lines.length !== cl.length) return [`${lines.length} clusters, the block has ${cl.length}`];
  lines.forEach((line, i) => {
    const c = cl[i], head = c.name + ' ';
    if (!line.startsWith(head)) { out.push(`line ${i + 1}: not cluster ${c.name}`); return; }
    const pairs = line.slice(head.length).split('|');
    if (pairs.length !== 3) { out.push(`${c.name}: ${pairs.length} pairs, a cluster has 3`); return; }
    const cells = pairs.flatMap((p) => p.split(' '));
    if (cells.length !== 6) { out.push(`${c.name}: ${cells.length} cells, a cluster has 6`); return; }
    cells.forEach((s, r) => { const v = cellValue(s); if (v < 0) out.push(`${c.name}: cell ${r + 1} is not six dots`); else if (!c.cells[r].includes(v)) out.push(`${c.name}: cell ${r + 1} = ${v}, not allowed there`); });
  });
  return out;
}

// checkFunction(vocab, text) → findings: a small JavaScript function read back with code of its own (no import from the
// gate's jsfn.mjs): its shape, the JavaScript engine's own parser, and every word, string and number against the vocabulary
const FN_SHAPE = /^function ([A-Za-z_$][\w$]*)\(((?:[A-Za-z_$][\w$]*)(?:, [A-Za-z_$][\w$]*)*)?\) \{\n {2}return ([^\n]+);\n\}$/;
const FN_WORDS = new Set(['typeof', 'void', 'new', 'this', 'null', 'undefined', 'true', 'false', 'instanceof', 'in']);
export function checkFunction(vocab, text) {
  if (!isObj(vocab) || typeof text !== 'string') return ['unreadable'];
  const m = text.match(FN_SHAPE); if (!m) return ['not-a-single-return-function'];
  const out = [], list = (k) => new Set(Array.isArray(vocab[k]) ? vocab[k].map(String) : []), idents = list('idents');
  if (!parsesAsJs(text)) out.push('js-syntax');
  if (!list('names').has(m[1])) out.push(`name ${m[1]} not in the vocabulary`);
  const params = m[2] ? m[2].split(', ') : [];
  for (const p of params) if (!idents.has(p) || FN_WORDS.has(p)) out.push(`parameter ${p} not in the vocabulary`);
  // the body: strings first (cut out), then numbers and words
  const body = m[3], strings = list('strings'), numbers = list('numbers');
  let rest = '';
  for (let i = 0; i < body.length;) {
    if (body[i] === "'") { const j = body.indexOf("'", i + 1); if (j < 0) { out.push('unclosed string'); break; } const s = body.slice(i + 1, j); if (!strings.has(s)) out.push(`string '${s}' not in the vocabulary`); rest += ' '; i = j + 1; }
    else { rest += body[i]; i++; }
  }
  for (const w of rest.match(/[A-Za-z_$][\w$]*|\d+(?:\.\d+)?/g) || []) {
    if (/^\d/.test(w)) { if (!numbers.has(w)) out.push(`number ${w} not in the vocabulary`); }
    else if (!FN_WORDS.has(w) && !idents.has(w)) out.push(`word ${w} not in the vocabulary`);
  }
  if (/["`\\]/.test(rest)) out.push('a character the format does not use');
  return out;
}

/** judge(spec, text) → { verdict, findings } — the independent re-check every minted structure must pass */
export function judge(spec, text) {
  try {
    if (!spec || typeof spec !== 'object' || typeof text !== 'string') return { verdict: 'REJECT', findings: ['malformed-output'] };
    const findings = [];
    if (spec.kind === 'json') {
      let v; try { v = JSON.parse(text); } catch { return { verdict: 'REJECT', findings: ['not-json'] }; }
      findings.push(...checkJson(spec.schema, v));
      if (spec.oracle === 'package' && validate(text) !== 'ok') findings.push('oracle:' + validate(text));
    } else if (spec.kind === 'template') {
      if (!matchTemplate(spec.template, text)) findings.push('template-mismatch');
      if (spec.lang === 'js' && !parsesAsJs(text)) findings.push('js-syntax');
    } else if (spec.kind === 'dotcube') findings.push(...readDotcube(spec.vocab, text));
    else if (spec.kind === 'jsfn') findings.push(...checkFunction(spec.vocab, text));
    else return { verdict: 'REJECT', findings: ['unknown-kind'] };
    return { verdict: findings.length ? 'REJECT' : 'ACCEPT', findings };
  } catch { return { verdict: 'REJECT', findings: ['judge-error'] }; }
}
