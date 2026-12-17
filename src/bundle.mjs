// bundle.mjs — what a stranger takes home: their schema (the gate) and their trained network in one JSON file, which this
// page (or the offline minter it writes) turns back into a working generator with no network connection. The gate is
// rebuilt from the schema on load and must come out the same size it was trained on, or the bundle is refused.
//   pack(spec, saved, meta, { half })  → bundle            unpack(bundle) → { spec, saved, meta } or { error }
//   f32 ↔ f16 ↔ base64 helpers         fingerprint(bytes) → a short FNV-1a hex digest that catches a damaged file
// Pure and total: no DOM, no I/O; a damaged or foreign file returns { error } and never throws.
export const FORMAT = 'gate-diffusion-bundle/1';
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

export function toBase64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const left = bytes.length - i, n = (bytes[i] << 16) | ((bytes[i + 1] | 0) << 8) | (bytes[i + 2] | 0);   // past the end reads as 0
    s += B64[(n >> 18) & 63] + B64[(n >> 12) & 63] + (left > 1 ? B64[(n >> 6) & 63] : '=') + (left > 2 ? B64[n & 63] : '=');
  }
  return s;
}
export function fromBase64(s) {
  if (typeof s !== 'string' || s.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(s)) return null;
  const pad = s.endsWith('==') ? 2 : s.endsWith('=') ? 1 : 0, full = new Uint8Array((s.length / 4) * 3), val = (c) => (c === '=' ? 0 : B64.indexOf(c));
  for (let i = 0, o = 0; i < s.length; i += 4, o += 3) {
    const n = (val(s[i]) << 18) | (val(s[i + 1]) << 12) | (val(s[i + 2]) << 6) | val(s[i + 3]);
    full[o] = (n >> 16) & 255; full[o + 1] = (n >> 8) & 255; full[o + 2] = n & 255;
  }
  return full.slice(0, full.length - pad);
}
// IEEE half precision, round to nearest even; out-of-range values saturate to the largest finite half
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function toHalf(x) {
  f32[0] = x; const b = u32[0], sign = (b >>> 16) & 0x8000, exp = (b >>> 23) & 0xff, man = b & 0x7fffff;
  if (exp === 0xff) return sign | (man ? 0x7e00 : 0x7c00);
  const e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7bff;
  if (e <= 0) { if (e < -10) return sign; const m = (man | 0x800000) >> (1 - e); return sign | ((m + 0x1000 + ((m >> 13) & 1) - 1) >> 13); }
  const r = man + 0xfff + ((man >> 13) & 1), mm = r >> 13;
  return mm === 0x400 ? sign | ((e + 1) << 10) : sign | (e << 10) | mm;
}
export function fromHalf(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}
export function fingerprint(bytes) { let h = 0x811c9dc5; for (let i = 0; i < bytes.length; i++) { h ^= bytes[i]; h = Math.imul(h, 0x01000193) >>> 0; } return h.toString(16).padStart(8, '0'); }

function encodeTensor(a, half) {
  if (half) return toBase64(new Uint8Array(Uint16Array.from(a, (x) => toHalf(x)).buffer));
  return toBase64(new Uint8Array(Float32Array.from(a).buffer));
}
function decodeTensor(s, half) {
  const b = fromBase64(s); if (!b) return null;
  if (half) { if (b.length % 2) return null; return Float32Array.from(new Uint16Array(b.buffer, b.byteOffset, b.length / 2), (h) => fromHalf(h)); }
  if (b.length % 4) return null;
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
}
/** pack(spec, saved, meta, opt) → a bundle object (JSON-ready) */
export function pack(spec, saved, meta = {}, opt = {}) {
  if (!spec || !saved || !saved.cfg || !saved.tensors) return null;
  const half = !!opt.half, tensors = {};
  let all = '';
  for (const [k, v] of Object.entries(saved.tensors)) { tensors[k] = encodeTensor(v, half); all += tensors[k]; }
  const dtype = half ? 'f16' : 'f32', bytes = new TextEncoder().encode(JSON.stringify(spec) + JSON.stringify(saved.cfg) + dtype + all);
  return { format: FORMAT, dtype, spec, cfg: saved.cfg, tensors, meta, fingerprint: fingerprint(bytes) };
}
/** unpack(bundle) → { spec, saved, meta } or { error } */
export function unpack(b) {
  try {
    if (!b || typeof b !== 'object' || b.format !== FORMAT) return { error: 'not a Gate Diffusion bundle' };
    if (!b.spec || !b.cfg || !b.tensors || typeof b.tensors !== 'object') return { error: 'the bundle is missing its schema or its network' };
    let all = ''; for (const v of Object.values(b.tensors)) all += v;
    if (fingerprint(new TextEncoder().encode(JSON.stringify(b.spec) + JSON.stringify(b.cfg) + b.dtype + all)) !== b.fingerprint) return { error: 'the bundle is damaged: its fingerprint does not match' };
    const tensors = {};
    for (const [k, v] of Object.entries(b.tensors)) { const t = decodeTensor(v, b.dtype === 'f16'); if (!t) return { error: `tensor ${k} is unreadable` }; tensors[k] = t; }
    return { spec: b.spec, saved: { cfg: b.cfg, tensors }, meta: b.meta || {} };
  } catch { return { error: 'the bundle could not be read' }; }
}
