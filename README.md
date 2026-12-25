# muse-glimmer-1.5-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for Meta's **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** paired with its companion **[Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)** parallel speculative draft model (`DFlash2`), specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the 30B dense model's untouched full 16-bit precision (`BF16`) text weights up to its **full native `1,048,576`-token (1M) context window** (skipping unused vision weights to keep cold memory at **54.5 GiB**) — delivering **14.9× faster** single-user generation, up to **942 tokens/s** across 64 simultaneous users (**3.3×** stock `mlx-lm` end-to-end throughput), and verified **4/4 needle-in-a-haystack accuracy up to 997,035 tokens (`16.2 tokens/s` decode at ~1M)** with **0.00 MB swap**.

## Performance at a Glance

![Muse-Glimmer-1.5-30B Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory) against the stock `mlx-lm` baseline (running untouched 16-bit `BF16` weights on Apple's MLX machine learning framework):

| Benchmark | Stock `mlx-lm` (BF16) | `muse-glimmer-1.5-metal` (BF16, 1M ctx) | Improvement |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (6-prompt median)** | 6.25 tokens/s | **92.9 tokens/s** (132.2 peak) | **14.9× median / 21.1× peak** (98.5% / 100.1% A/B vs 32K) |
| **Single-User Hardest Prompt (prose)** | 6.20 tokens/s | **42.9 tokens/s** | **6.9× faster** |
| **Single-User Creative (temp 0.6 / 1.0)** | 6.36 / 6.38 tokens/s | **93.7 / 88.2 tokens/s** (135.1 peak) | **14.7× / 13.8× faster** (exact lossless sampling) |
| **Code & File Editing (prompt-lookup)** | 6.31 tokens/s (6.19 e2e) | **395.8 tokens/s** (315.7 end-to-end) | **62.7× faster** decode (**51.0×** e2e), 100% exact |
| **4 / 8 / 16 Simultaneous Users (exact)** | — | **339.6 / 465.3 / 682.6 tokens/s** | **98.5%–99.7%** A/B retention, **100% bit-exact** (4/4, 8/8, 16/16) |
| **32 / 64 Simultaneous Users (deterministic)** | 386.2 / 495.4 combined | **864.8 / 942.3 tokens/s** combined (748.9 e2e) | **2.2× / 3.3×** e2e (64/64 exact vs 46/64 OK) |
| **64 Simultaneous Users (temperature 0.6)** | 719.5 combined (305.4 e2e) | **910.7 tokens/s** combined (671.6 end-to-end) | **+27%** combined / **2.2×** end-to-end |
| **4K / 16K Cold Prompt Reading** | 1,490 / 1,979 tokens/s | **1,978–2,146 / 2,073–2,090 tokens/s** | **98.4%–99.9%** A/B vs 32K (3/3 16K needle) |
| **4K / 16K Repeat Prompt Latency** | 320.7 / 323.3 ms exact | **1.9–2.2 ms / 2.9–3.7 ms** exact (**167 / 184 ms** tail) | **169× / 111×** exact (**13× / 40×** tail-edit) |
| **Cold RSS / 1M Peak Footprint / Swap** | 52.6 GiB (32K) | **54.5 GiB cold / 126 GiB peak at 1M / 0.00 MB swap** | **32× context (1M)**, zero short-context RAM growth |

## Full Native 1M Context Verification (`1,048,576` Tokens)

Only **13 of 52 layers** use global full attention (`HK=2, HD=128, BF16` = **13.0 KiB/token**, or **13.0 GiB per 1M stream**), while the remaining 39 layers use fixed-memory sliding-window attention (`window=2048`). Verified live over HTTP on a single 512 GB Apple M5 Ultra Mac Studio with **0.00 MB swap**:

| Context Rung | Exact Prompt Tokens | Cold Prefill | Decode (at Depth) | SSE Keepalives | Needle-in-a-Haystack | Swap Delta |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **64K** (`65,536`) | 65,425 | **1,851.5 tokens/s** (35.2 s) | **42.9 tokens/s** | 3 | **PASS** (154× warm tail-edit: **228.6 ms**) | 0.00 MB |
| **256K** (`262,144`) | 261,422 | **1,105.6 tokens/s** (236.3 s) | **32.3 tokens/s** | 23 | **PASS** | 0.00 MB |
| **512K** (`524,288`) | 522,702 | **722.5 tokens/s** (723.2 s) | **23.0 tokens/s** | 72 | **PASS** | 0.00 MB |
| **1M** (`1,000,000`) | **997,035** | **405.1 tokens/s** (2,460.6 s) | **16.2 tokens/s** | 245 | **PASS** | **0.00 MB** |

- **Zero Short-Context Regression:** Back-to-back uncontended A/B testing (`max_ctx=32,768` vs `1,048,576`) retained **98.5%** c1 median (`92.85` vs `94.23 tokens/s`), **100.1%** c1 peak (`126.70 tokens/s`), **98.5%–99.7%** across c4/c8/c16 with **100% bit-exact** parity across every slot, **98.4%–99.9%** 4K/16K cold prefill, and flat **54.5 GiB** cold RSS.
- **Full Capabilities & Guardrails:** Verified all 4 `reasoning_effort` levels (`low`, `medium`, `high`, `xhigh`), OpenAI streaming & non-streaming `tool_calls`, `/v1/completions`, Anthropic `/v1/messages` (streaming & non-streaming), 10-second SSE keepalives during long prefills, and clean **HTTP 400** rejection when prompts exceed `max_ctx`.

## Quality & Accuracy (gBench)

Evaluated live over HTTP with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **59.6%** raw overall | **64.2%** nuanced adjusted (+4.7)
- **Standout Suites:** `gsm8k` **100.0%**, `seal_tools` **91.4%**, `mmlu_redux` **90.0%**, `amc_aime` **80.0%**
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## How We Achieved These Improvements

- **Roofline-Saturating Apple M5 Matrix & Memory Kernels:** Built swizzled 16-bit Apple Metal 4.1 matrix multiplication kernels that share loaded weight tiles across workgroups in the M5 Ultra's on-chip cache, sustaining over **95%** of peak matrix-compute throughput during prompt reading and **95%** of unified memory bandwidth during decode.
- **Bit-Exact `DFlash2` Speculative Trees & Cross-Slot Packing:** Runs Meta's 5-layer `DFlash2` block-diffusion drafter in fast 4-bit tiles (while keeping its dynamic-convolution hypernetwork in full 16-bit precision) and builds adaptive speculative verification trees with 64-bit metadata verified in one target pass. Uniform split-reduction ordering across batch sizes guarantees **100% bit-exact** parity from 1 up to 64 concurrent users.
- **Lazy 2M-Token Elastic KV Pool & Tiered Prefix Cache:** Maps up to 64 concurrent slots dynamically across **512 × 4K blocks (`2,097,152` global tokens = 26 GiB lazy virtual)** — supporting 2× 1M, 1× 1M + 63× 16K, 4× 512K, 8× 256K, or 64× 32K — alongside a 6-slot tiered lazy prefix pool (1K system pin, 3× 64K medium LRU, 2× 1M full LRU). Demand faulting keeps cold RSS flat at **54.5 GiB** and peak unified Metal footprint at **126 GiB** even at 1M context with **0.00 MB swap**.
- **Exact Q0.64 RoPE, Split-KV Long-Context Attention & Adaptive Prefill:** Eliminates FP32 RoPE phase drift across 256K–1M positions using an exact 64-bit fixed-point fractional-turn table (`<= 2.7e-7` cos/sin error up to `1,048,576`). Automatically routes `>= 32K` global decode/verify to Split-KV NAX FlashAttention (sustaining **16.2 tokens/s** at 997K tokens) while leaving `< 32K` code paths untouched, and uses adaptive prefill chunking + 10-second SSE keepalives with client-disconnect cancellation.
- **Escalating Prompt-Lookup Decoding & Zero-Bubble Event Chaining:** Accelerates verbatim code and text editing up to **395.8 tokens/s** via longest-suffix prompt matching (up to 127 tokens/step). A 4-worker sticky tokenizer pool with bounded huge-prompt LRU caching pairs with zero-copy live-slot reuse and Metal 4.1 GPU event chaining inside a pure C++20 HTTP server with no Python on the decode path.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a structured engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Guides Apple M5 Ultra roofline analysis, stock `mlx-lm` baseline benchmarking, noise-controlled A/B experiments, and strict live HTTP accuracy verification across single-user, multi-user, and long-context tests.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges incremental plateaus to unlock structural improvements — including cross-slot speculative trees, lazy elastic memory pooling, and unified bit-exact multi-user matrix kernels.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings (no system memory tweaks required).
- **Software:** macOS 26.2 or newer, Xcode Command Line Tools (`clang++` with C++20 support; full Xcode is optional because Metal 4.1 shaders compile automatically at runtime), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

Download both the main 30B model and its companion `DFlash2` draft assistant:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B \
  --local-dir "$HOME/models/meta-models/Muse-Glimmer-1.5-30B"

hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --local-dir "$HOME/models/meta-models/Muse-Glimmer-1.5-30B-assistant"
```

### Build & Run

```bash
# 1. Set up the isolated Python environment (prompt chat-template helper)
uv sync

# 2. Build the native C++20 server (no full Xcode required; optional: make -j8 metallib)
make -j8 http

# 3. Start the server on port 8128 (defaults to native MAX_CTX=1048576; override via MAX_CTX / GLIMMER_KV_POOL_TOK)
./start.sh start

# Check status or stop cleanly
./start.sh status
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API
curl -s http://127.0.0.1:8128/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic Messages API
curl -s http://127.0.0.1:8128/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Meta Superintelligence Labs** — for releasing [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and its companion `DFlash2` speculative drafter [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant).
- **DFlash / Block Diffusion Drafting (`z-lab` / `incoai`)** — [`z-lab/dflash`](https://github.com/z-lab/dflash) for the target-feature-conditioned block-diffusion speculative drafting paradigm.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper** — [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) and [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) for lossless speculative verification and residual sampling theory.
- **`bleugreen` ([@bleugreen](https://github.com/bleugreen)) & `jundot` ([@jundot](https://github.com/jundot))** — [`oMLX` PR #6203](https://github.com/jundot/omlx/pull/6203) for inspiring our zero-extra-memory two-stage GPU batched top-k sampler.
- **Xupeng Miao et al.** — [*SpecInfer*](https://arxiv.org/abs/2305.09781) ([`flexflow/FlexFlow`](https://github.com/flexflow/FlexFlow)) for tree-structured speculative verification and bitmask attention.
- **Tri Dao et al. ([@tridao](https://github.com/tridao))** — [*FlashAttention-2*](https://arxiv.org/abs/2307.08691) ([`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention)) for online tiled-softmax attention and split-memory decoding.
- **Apoorv Saxena ([@apoorvumang](https://github.com/apoorvumang))** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) for lossless prompt n-gram drafting extended here with edit-boundary escalation.
- **Apple MLX Team** — [`ml-explore/mlx`](https://github.com/ml-explore/mlx) and [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) for the reference `BF16` implementation used for baseline benchmarking and exact logit parity verification.
- **Ultima Forge ([@VTX_727](https://x.com/VTX_727/status/2129959061118468563))** — for Apple Silicon Metal 4 matrix-tiling and roofline-driven prefill engineering discussions on Apple M5 Ultra.
- **Evaluation & Agentic Optimization Playbooks:** Google DeepMind [`gBench`](https://github.com/google-deepmind/gbench) for Golden Set and Tier 2 evaluation; [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
