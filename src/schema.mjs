// schema.mjs — turns what a stranger brings into the gate's grammar, and their examples into training grids.
//   JSON      a JSON Schema (the common subset), or none at all: the schema is then read off their examples
//   template  a code template with typed holes: {{ident}} {{ident:2-8}} {{idents:1-3}} {{int:0-99}} {{one:+|-|*}} {{text:1-12}}
//   dotcube   a Konomi dot-cube vocabulary (Thomas Frumkin's dot protocol): a BLOCK of clusters, six cells each, every cell a
//             2×3 grid of dots whose 6-bit pattern must be one the vocabulary allows for that cell's role
// The grammar it writes is never looser than what the stranger gave: every whole the gate allows is a whole their schema
// allows (src/judge.mjs re-checks that independently). Pure and total: bad input returns { error } and never throws.
import { lit, seq, alt, rep, chars, oneOf, int, words, obj, compileGrammar, tokenize } from './grammar.mjs';
import { jsfnIR, jsfnVocab, canonicalFunction } from './jsfn.mjs';

export const SAFE_CHARS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -_.:/@';
export const RESERVED = Object.freeze(['await', 'break', 'case', 'catch', 'class', 'const', 'continue', 'debugger', 'default', 'delete', 'do', 'else', 'enum', 'export', 'extends', 'false', 'finally', 'for', 'function', 'if', 'implements', 'import', 'in', 'instanceof', 'interface', 'let', 'new', 'null', 'package', 'private', 'protected', 'public', 'return', 'static', 'super', 'switch', 'this', 'throw', 'true', 'try', 'typeof', 'var', 'void', 'while', 'with', 'yield', 'arguments', 'eval', 'undefined', 'NaN', 'Infinity']);
export const DEFAULTS = Object.freeze({ strMax: 16, intMin: 0, intMax: 999, numMin: 0, numMax: 100, decimals: 2, arrMax: 4, enumMax: 12 });
const LOWER = 'abcdefghijklmnopqrstuvwxyz', IDENT_REST = LOWER + 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
const isObj = (x) => typeof x === 'object' && x !== null && !Array.isArray(x);

// ---- JSON Schema → grammar -------------------------------------------------------------------------------------------
// a pattern in the supported form: a run of [class] / \d / \w / literal pieces, each with an optional quantifier
export function patternToIR(pattern, maxLen) {
  let p = String(pattern);
  if (!p.startsWith('^') || !p.endsWith('$')) throw new Error(`pattern ${pattern}: anchor it with ^…$`);
  p = p.slice(1, -1);
  const items = []; let i = 0;
  const cls = (body) => {
    let out = ''; const b = Array.from(body);
    for (let k = 0; k < b.length; k++) {
      if (b[k] === '\\') { const e = b[++k]; if (e === undefined) throw new Error(`pattern ${pattern}: a class ends in a lone backslash`); out += e === 'd' ? '0123456789' : e === 'w' ? IDENT_REST + '_' : e; continue; }
      if (b[k + 1] === '-' && b[k + 2] !== undefined) { const a = b[k].codePointAt(0), z = b[k + 2].codePointAt(0); if (z < a) throw new Error(`pattern ${pattern}: bad range`); for (let c = a; c <= z; c++) out += String.fromCodePoint(c); k += 2; continue; }
      out += b[k];
    }
    return out;
  };
  while (i < p.length) {
    let set;
    if (p[i] === '[') { let j = i + 1; while (j < p.length && p[j] !== ']') j += p[j] === '\\' ? 2 : 1; if (j >= p.length || p[i + 1] === '^') throw new Error(`pattern ${pattern}: unsupported class`); set = cls(p.slice(i + 1, j)); i = j + 1; }
    else if (p[i] === '\\') { set = cls(p.slice(i, i + 2)); i += 2; }
    else if ('()|.*+?{'.includes(p[i])) throw new Error(`pattern ${pattern}: only [classes], \\d, \\w and plain characters with a count are supported`);
    else { set = p[i]; i++; }
    let min = 1, max = 1;
    const q = p.slice(i).match(/^(\{(\d+)(,(\d*))?\}|\+|\*|\?)/);
    if (q) {
      i += q[0].length;
      if (q[0] === '+') { min = 1; max = maxLen; } else if (q[0] === '*') { min = 0; max = maxLen; } else if (q[0] === '?') { min = 0; max = 1; }
      else { min = +q[2]; max = q[3] === undefined ? min : q[4] === '' ? maxLen : +q[4]; }
    }
    set = [...new Set(Array.from(set))].filter((c) => c !== '"' && c !== '\\').join('');
    if (!set) throw new Error(`pattern ${pattern}: a class with no writable characters`);
    items.push(set.length === 1 && min === max ? lit(set.repeat(min)) : chars(set, min, max));
  }
  return seq(items);
}
function jsonIR(s, path) {
  if (!isObj(s)) throw new Error(`${path}: a schema must be an object`);
  for (const k of ['oneOf', 'allOf', '$ref', 'uniqueItems', 'patternProperties', 'not', 'if']) if (k in s && s[k] !== false) throw new Error(`${path}: "${k}" is not supported`);
  if ('const' in s) return lit(JSON.stringify(s.const));
  if (Array.isArray(s.enum)) { if (!s.enum.length) throw new Error(`${path}: an empty enum`); return oneOf(s.enum.map((v) => JSON.stringify(v))); }
  if (Array.isArray(s.anyOf)) return alt(s.anyOf.map((x, i) => jsonIR(x, `${path}.anyOf[${i}]`)));
  const type = Array.isArray(s.type) ? s.type : [s.type];
  if (type.length > 1) return alt(type.map((t) => jsonIR({ ...s, type: t }, path)));
  switch (type[0]) {
    case 'string': {
      const maxLen = Math.min(Number.isInteger(s.maxLength) ? s.maxLength : DEFAULTS.strMax, 64), minLen = Number.isInteger(s.minLength) ? s.minLength : 0;
      if (minLen > maxLen) throw new Error(`${path}: minLength above maxLength`);
      return seq([lit('"'), s.pattern ? patternToIR(s.pattern, maxLen) : chars(SAFE_CHARS, minLen, maxLen), lit('"')]);
    }
    case 'integer': return int(Number.isFinite(s.minimum) ? Math.ceil(s.minimum) : DEFAULTS.intMin, Number.isFinite(s.maximum) ? Math.floor(s.maximum) : DEFAULTS.intMax);
    case 'number': {
      // every multiple of the step between the bounds, written the way JSON.stringify writes it
      const step = Number.isFinite(s.multipleOf) && s.multipleOf > 0 ? s.multipleOf : 10 ** -DEFAULTS.decimals;
      const dec = (String(step).split('.')[1] || '').length;
      if (/e/i.test(String(step)) || dec > 6) throw new Error(`${path}: multipleOf ${step} has too many decimal places (at most 6)`);
      const lo = Math.ceil((Number.isFinite(s.minimum) ? s.minimum : DEFAULTS.numMin) / step - 1e-9), hi = Math.floor((Number.isFinite(s.maximum) ? s.maximum : DEFAULTS.numMax) / step + 1e-9);
      if (hi < lo) throw new Error(`${path}: no multiple of ${step} between minimum and maximum`);
      if (hi - lo + 1 > 20000) throw new Error(`${path}: ${hi - lo + 1} possible numbers; narrow minimum/maximum or raise multipleOf (limit 20,000)`);
      const list = []; for (let k = lo; k <= hi; k++) list.push(String(Number((k * step).toFixed(dec))));
      return words(list);
    }
    case 'boolean': return oneOf(['true', 'false']);
    case 'null': return lit('null');
    case 'array': {
      const min = Number.isInteger(s.minItems) ? s.minItems : 0, max = Number.isInteger(s.maxItems) ? s.maxItems : Math.max(min, DEFAULTS.arrMax);
      return seq([lit('['), rep(jsonIR(s.items || { type: 'string' }, `${path}[]`), min, max, ','), lit(']')]);
    }
    case 'object': {
      const props = isObj(s.properties) ? s.properties : {}, req = Array.isArray(s.required) ? s.required : [];
      for (const r of req) if (!(r in props)) throw new Error(`${path}: required "${r}" has no schema`);
      return obj(Object.keys(props).map((k) => ({ key: JSON.stringify(k) + ':', value: jsonIR(props[k], `${path}.${k}`), required: req.includes(k) })));
    }
    default: throw new Error(`${path}: give a type (string, integer, number, boolean, null, array, object) or an enum`);
  }
}
export function jsonSchemaToIR(schema) { try { return { ir: jsonIR(schema, '$') }; } catch (e) { return { error: String(e.message || e) }; } }

// canonical(schema, value) → the value written the one way the grammar writes it: keys in the schema's order, no spaces
export function canonical(schema, v) {
  const walk = (s, x) => {
    if (!isObj(s)) return x;
    if (isObj(x) && isObj(s.properties)) { const o = {}; for (const k of Object.keys(s.properties)) if (k in x) o[k] = walk(s.properties[k], x[k]); for (const k of Object.keys(x)) if (!(k in o)) o[k] = x[k]; return o; }
    if (Array.isArray(x) && s.items) return x.map((y) => walk(s.items, y));
    if (Array.isArray(s.anyOf)) return x;
    return x;
  };
  try { return JSON.stringify(walk(schema, v)); } catch { return null; }
}

// inferSchema(values) → a JSON Schema read off the examples (the stranger can edit it before training)
export function inferSchema(values) {
  const vs = Array.isArray(values) ? values.filter((v) => v !== undefined) : [];
  if (!vs.length) return { type: 'object', properties: {} };
  const kind = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : Number.isInteger(v) ? 'integer' : typeof v);
  const kinds = [...new Set(vs.map(kind))];
  if (kinds.length === 2 && kinds.includes('integer') && kinds.includes('number')) return inferNumber(vs);
  if (kinds.length > 1) return { anyOf: kinds.map((k) => inferSchema(vs.filter((v) => kind(v) === k))) };
  switch (kinds[0]) {
    case 'boolean': return { type: 'boolean' };
    case 'null': return { type: 'null' };
    case 'integer': return { type: 'integer', minimum: Math.min(...vs), maximum: Math.max(...vs) };
    case 'number': return inferNumber(vs);
    case 'string': {
      const distinct = [...new Set(vs)];
      if (distinct.length <= DEFAULTS.enumMax && distinct.length * 2 <= vs.length) return { type: 'string', enum: distinct.sort() };
      const set = [...new Set(vs.join(''))].filter((c) => c >= ' ' && c !== '"' && c !== '\\' && c !== '\u007f').sort().join('');   // what JSON writes as itself
      const lens = vs.map((v) => v.length);
      const esc = set.replace(/[\\\]\[^-]/g, (c) => '\\' + c);
      return { type: 'string', pattern: `^[${esc || 'a'}]{${Math.min(...lens)},${Math.max(...lens)}}$`, minLength: Math.min(...lens), maxLength: Math.max(...lens) };
    }
    case 'array': return { type: 'array', items: inferSchema(vs.flat()), minItems: Math.min(...vs.map((a) => a.length)), maxItems: Math.max(...vs.map((a) => a.length)) };
    case 'object': {
      const keys = []; for (const o of vs) for (const k of Object.keys(o)) if (!keys.includes(k)) keys.push(k);
      const properties = {}; for (const k of keys) properties[k] = inferSchema(vs.filter((o) => k in o).map((o) => o[k]));
      return { type: 'object', properties, required: keys.filter((k) => vs.every((o) => k in o)) };
    }
    default: return { type: 'string' };
  }
}
function inferNumber(vs) {
  const dec = Math.min(4, Math.max(...vs.map((v) => { const s = String(v); return s.includes('.') ? s.split('.')[1].length : 0; })));
  if (dec === 0) return { type: 'integer', minimum: Math.min(...vs), maximum: Math.max(...vs) };
  return { type: 'number', minimum: Math.min(...vs), maximum: Math.max(...vs), multipleOf: Number((10 ** -dec).toFixed(dec)) };
}

// ---- code templates --------------------------------------------------------------------------------------------------
// parseTemplate(text) → [{ lit } | { hole: { type, min, max, values } }]
export function parseTemplate(text) {
  const parts = [], re = /\{\{([^{}]*)\}\}/g; let last = 0, m;
  const range = (s, d1, d2) => { if (s === undefined || s === '') return [d1, d2]; const r = s.match(/^(\d+)-(\d+)$/); if (!r || +r[1] > +r[2]) throw new Error(`hole range "${s}" must read like 1-8`); return [+r[1], +r[2]]; };
  while ((m = re.exec(text))) {
    if (m.index > last) parts.push({ lit: text.slice(last, m.index) });
    const [type, ...rest] = m[1].trim().split(':'); const arg = rest.join(':');
    if (type === 'ident') { const [a, b] = range(arg, 1, 8); if (a < 1) throw new Error('an ident is at least 1 letter'); parts.push({ hole: { type, min: a, max: b } }); }
    else if (type === 'idents') { const [a, b] = range(arg, 1, 3); parts.push({ hole: { type, min: a, max: b, len: 6 } }); }
    else if (type === 'int') { const r = arg.match(/^(-?\d+)-(-?\d+)$/); if (!r || +r[1] > +r[2]) throw new Error(`{{int:${arg}}} must read like int:0-99`); parts.push({ hole: { type, min: +r[1], max: +r[2] } }); }
    else if (type === 'one') { const values = arg.split('|'); if (!arg || values.some((v) => v === '')) throw new Error('{{one:a|b|c}} needs its choices'); parts.push({ hole: { type, values } }); }
    else if (type === 'text') { const [a, b] = range(arg, 1, 12); parts.push({ hole: { type, min: a, max: b } }); }
    else throw new Error(`unknown hole {{${m[1]}}}: use ident, idents, int, one or text`);
    last = re.lastIndex;
  }
  if (last < text.length) parts.push({ lit: text.slice(last) });
  if (!parts.some((p) => p.hole)) throw new Error('a template needs at least one {{hole}}');
  return parts;
}
const identIR = (a, b) => chars(IDENT_REST, a, b, RESERVED, LOWER);
export function templateToIR(text) {
  try {
    return { ir: seq(parseTemplate(String(text)).map((p) => p.lit !== undefined ? lit(p.lit) : p.hole.type === 'ident' ? identIR(p.hole.min, p.hole.max) : p.hole.type === 'idents' ? rep(identIR(1, p.hole.len), p.hole.min, p.hole.max, ', ') : p.hole.type === 'int' ? int(p.hole.min, p.hole.max) : p.hole.type === 'one' ? oneOf(p.hole.values) : chars(LOWER + ' ', p.hole.min, p.hole.max))) };
  } catch (e) { return { error: String(e.message || e) }; }
}

// ---- Konomi dot-cube (Thomas Frumkin's dot protocol) --------------------------------------------------------------------
// A cell is 2×3 dots over the six rings R0..R5 (R0 = 32 … R5 = 1), which the protocol names ground · signal / gate · heart /
// voice · mirror. A cluster is six cells in that order, written "ground signal|gate heart|voice mirror". A block is up to
// six named clusters, one per line.
export const RINGS = Object.freeze(['ground', 'signal', 'gate', 'heart', 'voice', 'mirror']);
export const cellText = (v) => Array.from({ length: 6 }, (_, r) => ((v >> (5 - r)) & 1 ? '●' : '○')).join('');
export const cellValue = (s) => (typeof s === 'string' && /^[●○]{6}$/.test(s) ? Array.from(s).reduce((a, c) => a * 2 + (c === '●' ? 1 : 0), 0) : -1);
export function dotcubeCells(vocab) {
  if (!isObj(vocab) || !Array.isArray(vocab.clusters) || !vocab.clusters.length || vocab.clusters.length > 6) throw new Error('a dot-cube vocabulary needs 1 to 6 clusters');
  const names = isObj(vocab.names) ? vocab.names : {};
  return vocab.clusters.map((c, ci) => {
    if (!isObj(c) || typeof c.name !== 'string' || !/^[a-z][a-z0-9-]{0,15}$/.test(c.name)) throw new Error(`cluster ${ci + 1}: a short lowercase name`);
    const cells = isObj(c.cells) ? c.cells : {};
    return { name: c.name, cells: RINGS.map((r) => {
      const list = Array.isArray(cells[r]) ? cells[r] : null;
      if (!list || !list.length) throw new Error(`cluster ${c.name}: cell ${r} needs its allowed values`);
      return [...new Set(list.map((x) => { const v = typeof x === 'number' ? x : names[x]; if (!Number.isInteger(v) || v < 0 || v > 63) throw new Error(`cluster ${c.name}: cell ${r}: "${x}" is not a 6-bit value or a named one`); return v; }))].sort((a, b) => a - b);
    }) };
  });
}
export function dotcubeToIR(vocab) {
  try {
    const cl = dotcubeCells(vocab);
    return { ir: seq(cl.map((c, ci) => seq([lit((ci ? '\n' : '') + c.name + ' '), ...c.cells.flatMap((vals, r) => [r === 2 || r === 4 ? lit('|') : r ? lit(' ') : lit(''), oneOf(vals.map(cellText))])]))) };
  } catch (e) { return { error: String(e.message || e) }; }
}

// ---- a stranger's whole input → a ready spec ---------------------------------------------------------------------------
// splitExamples(kind, text) → the example strings: JSON as an array or one per line; templates and dot-cubes split on a
// line holding only --- (or, for one-line templates, one per line; for dot-cubes, a blank line)
export function splitExamples(kind, text, source) {
  const t = String(text ?? '').replace(/\r\n/g, '\n').trim();
  if (!t) return [];
  if (kind === 'json') {
    if (t.startsWith('[')) { try { const a = JSON.parse(t); if (Array.isArray(a)) return a.map((v) => ({ value: v })); } catch { /* fall back to lines */ } }
    return t.split('\n').map((l) => l.trim()).filter(Boolean).map((l) => { try { return { value: JSON.parse(l) }; } catch { return { bad: l, why: 'not JSON' }; } });
  }
  if (/\n---\n/.test('\n' + t + '\n')) return ('\n' + t + '\n').split(/\n---\n/).map((s) => s.trim()).filter(Boolean).map((s) => ({ text: s }));
  if (kind === 'dotcube' || kind === 'jsfn') return t.split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean).map((s) => ({ text: s }));
  if (kind === 'template' && !String(source).includes('\n')) return t.split('\n').map((s) => s.trim()).filter(Boolean).map((s) => ({ text: s }));
  return [{ text: t }];
}
/** buildSpec({ kind, source, examples, oracle }) → { spec, machine, grids, texts, rejected, schema } or { error } */
export function buildSpec(input) {
  try {
    const kind = input && input.kind, ex = splitExamples(kind, input.examples, input.source);
    let spec, ir, schema = null;
    if (kind === 'json') {
      const src = String(input.source ?? '').trim();
      if (src) { try { schema = JSON.parse(src); } catch { return { error: 'the schema is not valid JSON' }; } }
      else schema = inferSchema(ex.filter((e) => 'value' in e).map((e) => e.value));
      const r = jsonSchemaToIR(schema); if (r.error) return { error: r.error };
      ir = r.ir; spec = { kind, schema, oracle: input.oracle || null };
    } else if (kind === 'template') {
      const r = templateToIR(input.source); if (r.error) return { error: r.error };
      ir = r.ir; spec = { kind, template: String(input.source), lang: input.lang || (/\bfunction\b|=>|\breturn\b|\bconst\b/.test(String(input.source)) ? 'js' : 'text') };
    } else if (kind === 'dotcube') {
      let v; try { v = typeof input.source === 'string' ? JSON.parse(input.source) : input.source; } catch { return { error: 'the vocabulary is not valid JSON' }; }
      const r = dotcubeToIR(v); if (r.error) return { error: r.error };
      ir = r.ir; spec = { kind, vocab: v };
    } else if (kind === 'jsfn') {
      // small JavaScript functions: the vocabulary is given, or read off the examples (like a JSON schema read off examples)
      let v = null; const src = typeof input.source === 'string' ? input.source.trim() : input.source;
      if (src) { try { v = typeof src === 'string' ? JSON.parse(src) : src; } catch { return { error: 'the vocabulary is not valid JSON' }; } }
      else v = jsfnVocab(ex.map((e) => canonicalFunction(e.text)).filter(Boolean));
      const r = jsfnIR(v); if (r.error) return { error: r.error };
      ir = r.ir; spec = { kind, vocab: v };
    } else return { error: 'kind must be json, template, dotcube or jsfn' };
    const c = compileGrammar(ir); if (c.error) return { error: c.error };
    const machine = c.machine, grids = [], texts = [], rejected = [];
    ex.forEach((e, i) => {
      const text = 'value' in e ? canonical(schema, e.value) : kind === 'jsfn' ? canonicalFunction(e.text) : e.text;
      if (text == null) { rejected.push({ n: i + 1, why: e.why || 'unreadable' }); return; }
      const g = tokenize(machine, text);
      if (!g) rejected.push({ n: i + 1, why: 'does not fit the schema' }); else { grids.push(g); texts.push(text); }
    });
    return { spec, machine, grids, texts, rejected, schema };
  } catch (e) { return { error: String(e && e.message || e) }; }
}
