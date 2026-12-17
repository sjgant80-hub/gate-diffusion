import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

// the vendored engines, pinned byte for byte to the gated originals they came from
const PINS = {
  'vendor/stitch/nn.mjs': '918c87c899932c5105f7553e99abb491f137416dc5fc537603b4fbf7565c041a',   // platonic-stitch f5ae94f src/nn.mjs
  'vendor/stitch/kernel.mjs': '6efe352716e1e150d3f25d16f3beb3f6e5f482f941e49290a3a47adea76d2775', // platonic-stitch f5ae94f src/kernel.mjs
  'vendor/femto/validate.mjs': '568b06efba8155c772f85e64c4e433b51ba9c6b33f655ed588573ad7b2f15052', // femto-cube f102bf9 src/validate.mjs
};
test('every vendored engine is byte for byte the gated original', () => {
  for (const [f, h] of Object.entries(PINS)) assert.equal(createHash('sha256').update(readFileSync(new URL('../' + f, import.meta.url))).digest('hex'), h, f);
});
