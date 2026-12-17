import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as G from '../src/grammar.mjs';

// The determinised automaton's own state limit, hit exactly. "Up to 17 of a/b, then a, then exactly 12 of a/b" needs 33 NFA
// states but 57,342 states once determinised (it must remember which of the last 12 letters could have been that a);
// beside it, a chain of 2,659 fresh tokens adds exactly 2,659 more: 60,001 in all, one past the limit, from 2,691 NFA
// states (well inside the NFA's own limit). Counted with an uncapped copy of the compiler.
test('the determinised automaton refuses its 60,001st state', () => {
  const { seq, rep, oneOf, lit, alt } = G;
  const main = seq([rep(oneOf(['a', 'b']), 0, 17), lit('a'), rep(oneOf(['a', 'b']), 12, 12)]);
  const r = G.compileGrammar(alt([main, seq(Array.from({ length: 2659 }, (_, i) => oneOf(['z' + i])))]));
  assert.equal(r.error, 'grammar too large: too many states');
});
