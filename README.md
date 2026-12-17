**Live: https://sjgant80-hub.github.io/gate-diffusion/**

# Gate Diffusion

Bring a JSON Schema (or just examples), a code template, or a Konomi dot-cube vocabulary. Gate Diffusion compiles it into
a gate, trains a small denoising network on your examples in your browser (WebGPU), and mints new structures from noise
in 8 parallel steps. Every structure is valid by construction, and checked again by an independent judge. Export the
generator as one file and mint offline.

The sealed run (claims registered and sealed first; [data/run.json](data/run.json); 4 presets × 3 seeds + 3 stranger sets,
in the page, on this machine's graphics chip):

| Claim | Result | |
| --- | --- | --- |
| **D1** every minted structure passes the independent judge | **2,784 of 2,784**, 0 failures (the network alone: 0 of 384 valid) | pass |
| **D2** ≥ 4× faster than the same network left to right | **2.79×** pooled (dot-cube 4.1×, package 3.4×, service 2.3×, code 2.2×); 8 network calls against 24–39 | **red** |
| **D3** ≥ 90% new, and +0.20 on the data's regularities over the gate alone, every preset | **99.5%** new; package +0.53, service +0.59, dot-cube +0.76, code **+0.1999** | **red** (code, by 0.0001) |
| **D4** a stranger's schema: ≤ 60 s training, 100% valid, held-out loss ≤ 0.75 × the gate alone | invoice ×0.71, recipe (no schema) ×0.40, SQL ×0.37; 32/32 valid each | pass |

The reds stay red; their causes and the next round are on the page. Attempts that produced no record: [RUNS.md](RUNS.md).

## Use it

Open the live page. Pick a schema at the top and press **Mint from noise** to watch the race. Then, in **Train a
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
| The sealed protocol, presets, claims, bundle | `src/protocol.mjs`, `src/presets.mjs`, `src/claims.mjs`, `src/bundle.mjs` |

```
node --test test/*.test.mjs                       # every kernel's tests, the page build, the house ship gate
node scripts/gates.mjs --witness <witness.mjs>    # the mutation gate, file by file → data/gates.json
node scripts/seal.mjs --check                     # nothing sealed has changed since the seal
node scripts/record-serve.mjs & node scripts/headless.mjs units  # make the sealed run again (WebGPU, headless Chrome, unit by unit)
node scripts/mint.mjs <bundle.json> 1000 > minted.jsonl          # mint from an exported generator on the command line
```

The claims, the protocol and the bars are in [CLAIMS.md](CLAIMS.md); the seal is [SEAL.json](SEAL.json).

MIT licence (holder Simon Gant). Built by Kar. Supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
