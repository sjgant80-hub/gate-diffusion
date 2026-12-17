**Live: https://sjgant80-hub.github.io/gate-diffusion/**

# Gate Diffusion

Bring a JSON Schema (or just examples), your own small JavaScript functions, a code template, or a Konomi dot-cube
vocabulary. Gate Diffusion compiles it into a gate, trains a small denoising network on your examples in your browser
(WebGPU), and mints new structures from noise in 8 parallel steps. Every structure is valid by construction, and checked
again by an independent judge. Export the generator as one file and mint offline.

## Round 2 (sealed `b9bdfc7aadbc` before the run; [data/run2.json](data/run2.json))

Trained on four real corpora (2,306 npm package.json, 472 pyproject.toml, 8,003 docker-compose services, 1,117
JavaScript functions; split once by hash, held out never trained), the lattice draw moved onto WebGPU, every timed unit
started on a quiet machine (CPU load ≤ 35% before it). Bars unmoved from round 1.

| Claim | Result | |
| --- | --- | --- |
| **D1** every minted structure passes the independent judge | **6,880 of 6,880**, 0 failures, every gated mode on every unit (the network alone: 0 of 384 valid) | pass |
| **D2** ≥ 4× faster than the same network left to right | **2.72×** pooled with the GPU draw (compose 3.8×, npm 3.5×, pyproject 2.5×, JavaScript 1.7×); 2.73× with the CPU draw; 8 network calls against 14–45 | **red** |
| **D3** ≥ 90% new, and +0.20 on the real data's regularities over the gate alone, every preset | **99.9%** new; lift pyproject +0.42, JavaScript +0.16, compose −0.01, npm none applicable (the samples carry no optional fields) | **red** |
| **D4** a stranger's own data: ≤ 60 s training, 100% valid, held-out loss ≤ 0.75 × the gate alone | healthcheck (its own schema) ×0.60, compose build (no schema) ×0.48, own functions (no vocabulary) **×0.84**; 32/32 valid each, ≤ 60.5 s | **red** (one of three) |

The named causes: on real, mostly optional structure the sampler (temperature 0.5, surest cells committed first)
collapses to the shortest valid skeleton, though held-out loss shows the networks learned the data (×0.38 to ×0.74 of the
gate alone). That leaves the regularities nothing to apply to (D3), and leaves left to right only 14 to 45 calls (D2).
Each diffusion step is dominated by the network's forward pass, not the draw. And a stranger's 1,132-name vocabulary is
too large to train in 60 s (D4). The next round, the ablation and every attempt are on the page and in
[CLAIMS.md](CLAIMS.md) and [RUNS.md](RUNS.md). Round 1's record ([data/run.json](data/run.json)) is unchanged.

## Use it

Open the live page. Pick a schema at the top (the real presets first) and press **Mint from noise** to watch the race. Then, in **Train a
generator on your own data**, paste or load your schema and examples, press **Check**, **Train**, **Mint from your
model**, and download the minted structures, the model bundle, or the offline minter (this page with your model inside).

## How it is built

| Organ | File |
| --- | --- |
| The gate: grammar → deterministic token automaton; allowed tokens per cell; one whole valid grid drawn from per-cell odds | `src/grammar.mjs` |
| Schema reader: JSON Schema, schemas read off examples, code templates, Konomi dot-cube vocabularies | `src/schema.mjs` |
| The independent judge (forked from femto-cube's centre gate; femto-cube's config validator vendored) | `src/judge.mjs` |
| The denoiser: embeddings, a global reading, a local window, a self-attention head | `src/denoiser.mjs` |
| Engine: platonic-stitch's gated `nn.mjs` (gemm + AdamW), vendored byte for byte; WebGPU gemm forked to tiles | `vendor/stitch/`, `page/gpu.mjs` |
| Diffusion: gate-scored training, the 8-step sampler, the baselines | `src/diffuse.mjs` |
| JavaScript functions as a schema kind: one token per name | `src/jsfn.mjs` |
| The lattice draw: reference algorithm, and its WGSL port | `src/draw.mjs`, `page/gpu.mjs` |
| Real corpora, their regularities, round 2's protocol and claims | `src/real.mjs`, `data/corpus/`, `scripts/corpus/`, `src/protocol2.mjs`, `src/claims2.mjs` |
| The sealed protocol, presets, claims, bundle | `src/protocol.mjs`, `src/presets.mjs`, `src/claims.mjs`, `src/bundle.mjs` |

```
node --test test/*.test.mjs                       # every kernel's tests, the page build, the house ship gate
node scripts/gates.mjs --witness <witness.mjs>    # the mutation gate, file by file → data/gates.json
node scripts/seal.mjs --check                     # nothing sealed has changed since the seal
node scripts/record-serve.mjs 8819 & GD_PORT=8819 node scripts/headless.mjs units2  # make round 2's sealed run again (WebGPU, headless Chrome)
node scripts/mint.mjs <bundle.json> 1000 > minted.jsonl          # mint from an exported generator on the command line
```

The claims, the protocol and the bars are in [CLAIMS.md](CLAIMS.md); the seal is [SEAL.json](SEAL.json).

MIT licence (holder Simon Gant). Built by Kar. Supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
