**Live: https://sjgant80-hub.github.io/gate-diffusion/**

# Gate Diffusion

Bring a JSON Schema (or just examples), a code template, or a Konomi dot-cube vocabulary. Gate Diffusion compiles it into
a gate, trains a small denoising network on your examples in your browser (WebGPU), and mints new structures from noise
in 8 parallel steps. Every structure is valid by construction, and checked again by an independent judge. Export the
generator as one file and mint offline.

| | |
| --- | --- |
| **8** | network calls per batch of structures, however long the structure (left to right takes one per open cell) |
| **0** | invalid structures the gate can let through: every output is a path of the schema's automaton |
| **4** | claims (D1–D4) registered and sealed before the run, judged on the page from the record |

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
node scripts/record-serve.mjs & node scripts/headless.mjs seal   # make the sealed run again (WebGPU, headless Chrome)
```

The claims, the protocol and the bars are in [CLAIMS.md](CLAIMS.md); the seal is [SEAL.json](SEAL.json).

MIT licence (holder Simon Gant). Built by Kar. Supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
