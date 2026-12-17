# Gate Diffusion: the claims, registered before the sealed run

This file is committed, with the seal (`SEAL.json`), before the run is made. The verdicts are worked out by
`src/claims.mjs` from the recorded run (`data/run.json`), and the bars in that file are the bars below. A claim that
fails stays on the page, failed, in red. No bar is moved after the run.

## The protocol (src/protocol.mjs, sealed)

* Four presets: `package` (package.json, also re-checked by femto-cube's exact config validator), `service` (a
  deployment config), `code` (a JavaScript function from a template, also re-checked by the JavaScript engine's own
  parser), `dotcube` (a Konomi dot-cube block: six clusters × six cells of 2×3 dots).
* Three seeds: 101, 202, 303. Per preset and seed: 500 training examples and 100 held-out examples from the preset's
  seeded generator; a fresh network trained 400 steps (batch 32, AdamW, lr 3e-3); then 32 structures minted by each mode.
* Modes: **gate diffusion** (8 steps), **left to right** (the same network and the same gate, one cell per network call,
  in the gate's fastest left-to-right form, forced cells free), **gate alone** (no network, uniform over valid grids),
  **network alone** (the gate off). Diffusion and left to right each run three times, interleaved; each keeps its median
  wall-clock, and every repetition's structures are judged.
* Three stranger sets in `data/stranger/` (an invoice line with its own JSON Schema, a recipe card with no schema, a SQL
  query template), written once before the seal, never trained on before the run. Each: 300 training examples, 100
  held out, a 60-second wall-clock training budget, then 32 structures minted by diffusion.
* Every minted structure is checked by `src/judge.mjs`, which shares no code with the gate (the maker is never the
  verifier: Gary W. Floyd's DSI rule).
* The run is made in the page itself, on this machine's graphics chip (WebGPU), in a headless Chrome
  (`scripts/headless.mjs seal`).

## The claims

**D1 · Every minted structure passes the gate.** The independent judge accepts 100% of every structure the gated modes
(diffusion, left to right, gate alone) minted, on every preset and seed, and every stranger set's diffusion structures:
0 failures, and no preset or stranger set errors.

**D2 · Parallel diffusion is at least 4× faster than left to right.** Wall-clock to mint the same number of structures,
pooled over every preset and seed (sum of left-to-right medians ÷ sum of diffusion medians) ≥ 4.0×. The per-preset
factors are shown beside it.

**D3 · It generalises: new values, learned regularities.** At least 90% of diffusion-minted structures, pooled, are not
a copy of a training example, AND on every preset the model follows the regularities its data carries (and the gate
does not know) at least 0.20 more often than the gate alone (mean over seeds).

**D4 · A stranger's schema mints valid structures within 60 seconds of training.** On each of the three stranger sets:
training stops by 60 s (one second of slack for the last step), 100% of the 32 minted structures pass the judge, and
held-out loss is at most 0.75 × what the gate alone pays (the model has learned at least a quarter of the uncertainty
the gate leaves).

## Run attempts

**Attempt 1** (seal `7fe133eaee73`, commit `7797b7d`): stopped after 85 minutes, at dotcube seed 101, with "the network
could not run"; nothing was recorded and no record was published. Diagnosed cause (dotcube alone trains cleanly; the failure is cumulative): the WebGPU backend pooled every buffer it ever
used and never freed one, so a long run's many shapes exhausted memory and an allocation failed inside the network's
forward pass. Fix (in the second seal): the pool is capped at 192 MB and emptied between units of the run, and the
protocol records an error against a unit (which fails D1) instead of stopping. The bars above did not change.

## What is not claimed

The network is small (it trains in a minute in a browser); the regularities it learns are those a few hundred examples
carry. Speed is measured on this machine, under whatever else it was running. The numbers are one sealed run.
