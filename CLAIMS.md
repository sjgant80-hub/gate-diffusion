# Gate Diffusion: the claims, registered before each sealed run

# Round 2 (sealed 2026-12-17, before any round-2 training or timing was read)

Round 1's record stands as it was ([data/run.json](data/run.json), seal `f5bdb68eaa8b`, its section below). Round 2 changes
the **input** substrate and moves the lattice draw onto the graphics chip. The network, its size, its training budget and
the sampler's schedule are round 1's, unchanged. The bars are round 1's, unmoved. The verdicts are worked out by
`src/claims2.mjs` from `data/run2.json`.

## What round 2 fixes (round 1's reds and their named causes)

* **D3 red** (code lift +0.1999, bar 0.20). Named cause: the network learned from a few hundred examples drawn from a tiny
  synthetic generator, so the regularities it could learn were those a tiny pool carries; it copied values instead of
  learning the structure. Round 1's own trace also measured the mechanism on code: identifiers were written letter by
  letter, so copying a parameter name into the body took a run of cells drawn independently. Round 2: **real, varied
  corpora** (below), and real code read the way code is written, every identifier, string and number one token
  (`src/jsfn.mjs`).
* **D2 red** (2.79× pooled, bar 4×). Named cause: the lattice draw (the gate's per-step sampling) ran on the CPU, grid by
  grid; and round 1 was timed while the laptop sat at 100% CPU under other builds (a confound, stated then). Round 2:
  **the lattice draw on WebGPU** (`src/draw.mjs` is the algorithm, `page/gpu.mjs` runs it in WGSL: one workgroup per
  grid, every state and cell of a phase in parallel, only the finished grid read back; it must reproduce the reference
  draw on a test grammar before it is used, and every grid it returns is re-checked by the gate on the CPU), and **timing
  on a quiet machine**: before each timed unit the driver samples the CPU load and waits for ≤ 35%, and writes the load
  into the record.

## The real corpora (scripts/corpus/, data/corpus/; split ONCE by a hash of the text, about 1 in 5 held out)

| Preset | Source | Records (distinct) | Train / held out |
| --- | --- | --- | --- |
| `npm` | the published package.json of real npm packages (registry.npmjs.org, crawled from local installs' dependencies) | 2,306 | 1,834 / 472 |
| `pyproject` | the pyproject.toml of the most-downloaded PyPI projects' source repositories ([build-system] + [project]) | 472 | 389 / 83 |
| `compose` | one service of a docker-compose file in public GitHub repositories (13,257 files fetched) | 8,003 | 6,366 / 1,637 |
| `js` | single-return JavaScript functions in npm packages (permissive licences only), canonical spacing | 1,117 | 901 / 216 |

Each record is projected onto the fields the preset's schema covers (the field list is in each corpus file's `note`),
with its real values. Each preset's **regularities** (`src/real.mjs`) are facts of the format the gate does not know:
npm, a test runner named in the test script is installed, and the type declarations sit beside main; pyproject, the
build backend's own package is required, and the version is declared exactly once (PEP 621); compose, the container
port, the environment variables and the data path belong to the service's image; js, every parameter is read, `typeof`
is compared with a name typeof returns, `new` constructs a capitalised name. Measured on the training splits before the
seal: npm 0.911, pyproject 1.000, compose 0.983, js 0.973.

## The protocol (src/protocol2.mjs, sealed)

* Four real presets × seeds 101, 202, 303. Per unit: the training split in the seed's order (at most 2,000), 400 training
  steps (batch 32, AdamW, lr 3e-3), held-out loss on the first 200 held-out records, then 32 structures by each mode:
  **diffusion with the lattice draw on the GPU**, **diffusion with it on the CPU**, **left to right** (the three timed,
  interleaved, three repetitions, medians), the **gate alone** and the **network alone**.
* Three NEW stranger sets (`data/stranger2/`, real data, never run before this seal), each 300 to train on, 100 held out,
  a 60-second budget: compose healthcheck blocks with the stranger's own JSON Schema; compose build blocks with no schema;
  the stranger's own JavaScript functions with no vocabulary.
* Ablation, one piece at a time: **corpus** — the same schema and budget trained on a tiny pool of 40 real examples
  (round 1's condition: few distinct values), seed 101, every real preset; **draw** — GPU against CPU lattice draw, same
  network, same unit; **frozen secondary** — round 1's synthetic presets (`src/protocol.mjs`, unchanged) on seeds 101,
  202, 303, with the GPU draw. The frozen check is secondary: the primary result is the real corpora's sealed held-out set.
* Every minted structure is judged by `src/judge.mjs`, which shares no code with the gate (Gary W. Floyd's DSI rule: the
  maker is never the verifier). For js it reads the function back with the JavaScript engine's own parser and its own
  word scan.
* In the page, in headless Chrome on this machine's graphics chip, one fresh browser per unit (`scripts/headless.mjs units2`).

## The claims

**D1 · Every minted structure passes the gate.** The independent judge accepts 100% of every structure the gated modes
minted (diffusion with the GPU draw and with the CPU draw, left to right, the gate alone), on every preset, every seed,
every stranger set and every ablation unit: 0 failures, and no unit errors.

**D2 · Parallel diffusion is at least 4× faster than left to right.** Wall-clock to mint the same number of structures,
pooled over the four real presets and three seeds (sum of left-to-right medians ÷ sum of GPU-draw diffusion medians)
≥ 4.0×, every unit's diffusion drawn on the GPU, on a quiet machine (CPU load sampled before each timed unit ≤ 35%).

**D3 · It generalises: new values, learned regularities.** At least 90% of diffusion-minted structures, pooled over the
four real presets, are not a copy of a training example, AND on every real preset the model follows the real data's
regularities at least 0.20 more often than the gate alone (mean over seeds).

**D4 · A stranger's schema mints valid structures within 60 seconds of training.** On each of the three round-2 stranger
sets: training stops by 60 s (one second of slack for the last step), 100% of the 32 minted structures pass the judge, and
held-out loss is at most 0.75 × what the gate alone pays.

## Round 2 run attempts

Written in [RUNS.md](RUNS.md), whether or not an attempt produced a record.

---

# Round 1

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
