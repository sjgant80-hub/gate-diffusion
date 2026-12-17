import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../src/bundle.mjs';

test('base64 round-trips every length and refuses garbage', () => {
  for (let n = 0; n < 40; n++) { const b = Uint8Array.from({ length: n }, (_, i) => (i * 37 + n) & 255); assert.deepEqual(B.fromBase64(B.toBase64(b)), b); }
  assert.equal(B.toBase64(Uint8Array.from([0, 0, 0])), 'AAAA'); assert.equal(B.toBase64(Uint8Array.from([255])), '/w=='); assert.equal(B.toBase64(Uint8Array.from([251, 255])), '+/8=');
  assert.equal(B.toBase64(new TextEncoder().encode('Man')), 'TWFu'); assert.equal(B.toBase64(new TextEncoder().encode('Ma')), 'TWE='); assert.equal(B.toBase64(new TextEncoder().encode('M')), 'TQ==');
  assert.deepEqual([...B.fromBase64('TWE=')], [77, 97]); assert.deepEqual([...B.fromBase64('TQ==')], [77]);
  for (const bad of ['abc', 'ab!=', 5, null, 'a===', 'TQ= ']) assert.equal(B.fromBase64(bad), null, String(bad));
  assert.deepEqual(B.fromBase64(''), new Uint8Array(0));
});

test('half precision: exact where it can be, rounded to nearest, saturating at the edges', () => {
  for (const x of [0, 1, -1, 0.5, 2, 65504, -65504, 0.000060975551605224609375, 2 ** -24, 1.5, 1024, 0.333251953125]) assert.equal(B.fromHalf(B.toHalf(x)), x, String(x));
  assert.equal(B.toHalf(1), 0x3c00); assert.equal(B.toHalf(-2), 0xc000); assert.equal(B.toHalf(65504), 0x7bff); assert.equal(B.toHalf(1e6), 0x7bff); assert.equal(B.toHalf(-1e6), 0xfbff);
  assert.equal(B.toHalf(Infinity), 0x7c00); assert.equal(B.toHalf(-Infinity), 0xfc00); assert.ok(Number.isNaN(B.fromHalf(B.toHalf(NaN))));
  assert.equal(B.toHalf(70000), 0x7bff); assert.equal(B.toHalf(65536), 0x7bff); assert.equal(B.toHalf(2 ** -20), 16); assert.equal(B.toHalf(2 ** -22), 4); assert.equal(B.toHalf(1.5 * 2 ** -25), 1); assert.equal(B.toHalf(2 ** -25), 0); assert.equal(B.toHalf(1.5 * 2 ** -26), 0);
  assert.equal(B.toHalf(2 ** -30), 0); assert.equal(B.toHalf(-(2 ** -30)), 0x8000); assert.equal(B.toHalf(2 ** -24), 1); assert.equal(B.toHalf(2 ** -15), 0x0200);
  assert.equal(B.fromHalf(B.toHalf(1 + 2 ** -11)), 1); assert.equal(B.fromHalf(B.toHalf(1 + 3 * 2 ** -11)), 1 + 2 ** -9);
  assert.equal(B.fromHalf(B.toHalf(2047.5)), 2048); assert.equal(B.toHalf(65519), 0x7bff);
  assert.equal(B.fromHalf(0x7c00), Infinity); assert.equal(B.fromHalf(0xfc00), -Infinity); assert.equal(B.fromHalf(0x8001), -(2 ** -24));
  for (let k = 0; k < 2000; k++) { const x = Math.sin(k * 12.9898) * 50, y = B.fromHalf(B.toHalf(x)); assert.ok(Math.abs(y - x) <= Math.abs(x) * 2 ** -11 + 1e-7, `${x} → ${y}`); }
});

test('fingerprint is FNV-1a', () => {
  assert.equal(B.fingerprint(new Uint8Array(0)), '811c9dc5'); assert.equal(B.fingerprint(new TextEncoder().encode('a')), 'e40c292c');
  assert.notEqual(B.fingerprint(Uint8Array.from([1, 2])), B.fingerprint(Uint8Array.from([2, 1])));
});

test('pack → unpack gives the network back, and a damaged or foreign file is refused', () => {
  const saved = { cfg: { V: 3, L: 2, d: 2 }, tensors: { E: Float32Array.from([0.1, -2.5, 3e-3, 7]), P: Float32Array.from([1, 2]) } }, spec = { kind: 'json', source: '{}' };
  const b = B.pack(spec, saved, { steps: 9 }), u = B.unpack(JSON.parse(JSON.stringify(b)));
  assert.equal(b.format, B.FORMAT); assert.equal(b.dtype, 'f32'); assert.deepEqual(u.spec, spec); assert.deepEqual(u.meta, { steps: 9 }); assert.deepEqual(u.saved.cfg, saved.cfg);
  assert.deepEqual(u.saved.tensors.E, saved.tensors.E); assert.deepEqual(u.saved.tensors.P, saved.tensors.P);
  const h = B.unpack(B.pack(spec, saved, {}, { half: true }));
  assert.equal(B.pack(spec, saved, {}, { half: true }).dtype, 'f16'); assert.ok(Math.abs(h.saved.tensors.E[0] - 0.1) < 1e-3); assert.equal(h.saved.tensors.E[3], 7);
  assert.ok(B.pack(spec, saved, {}, { half: true }).tensors.E.length < b.tensors.E.length);
  const bad = JSON.parse(JSON.stringify(b)); bad.tensors.E = bad.tensors.E.replace(/^./, (c) => (c === 'A' ? 'B' : 'A'));
  assert.match(B.unpack(bad).error, /damaged/);
  const swapped = JSON.parse(JSON.stringify(b)); swapped.spec.source = '{"type":"x"}'; assert.match(B.unpack(swapped).error, /damaged/);
  assert.match(B.unpack({ ...b, format: 'other/1' }).error, /not a Gate Diffusion bundle/);
  assert.match(B.unpack({ ...b, spec: null }).error, /missing/); assert.match(B.unpack({ ...b, tensors: 'x' }).error, /missing/); assert.match(B.unpack({ ...b, cfg: null }).error, /missing/);
  const fp = (dtype, t) => B.fingerprint(new TextEncoder().encode(JSON.stringify(spec) + JSON.stringify(saved.cfg) + dtype + t));
  const forged = (dtype, t) => ({ format: B.FORMAT, dtype, spec, cfg: saved.cfg, tensors: { E: t }, fingerprint: fp(dtype, t) });
  assert.match(B.unpack(forged('f32', 'AAA=')).error, /tensor E is unreadable/);
  assert.match(B.unpack(forged('f16', 'AA==')).error, /tensor E is unreadable/);
  assert.equal(B.unpack(forged('f16', 'AAA=')).saved.tensors.E.length, 1);
  assert.match(B.unpack(forged('f32', '!!!!')).error, /unreadable/);
  assert.match(B.unpack({ ...b, dtype: 'f16' }).error, /damaged/);
  assert.equal(B.pack(null, saved), null); assert.equal(B.pack(spec, null), null); assert.equal(B.pack(spec, { cfg: {} }), null);
  assert.match(B.unpack(null).error, /not a Gate Diffusion/); assert.match(B.unpack({ format: B.FORMAT, spec, cfg: {}, get tensors() { throw new Error('x'); } }).error, /could not be read/);
  assert.deepEqual(B.unpack({ ...b, meta: undefined }).meta, {});
});
