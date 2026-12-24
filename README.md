# muse-glimmer-1.5-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for Meta's **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** paired with its companion **[Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)** parallel speculative draft model (`DFlash2`), specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the 30B dense model's untouched full 16-bit precision (`BF16`) text weights and conversation memory cache (skipping unused vision weights to stay at a compact **54.5 GB**) — delivering **14.9× faster** single-user generation and up to **942 tokens/s** across 64 simultaneous users (**3.3×** stock `mlx-lm` end-to-end throughput, 64/64 exact vs 46/64 OK) with 100% mathematically identical output.

## Performance at a Glance

![Muse-Glimmer-1.5-30B Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory) against the stock `mlx-lm` baseline (running untouched 16-bit `BF16` weights on Apple's MLX machine learning framework):

| Benchmark | Stock `mlx-lm` (BF16) | `muse-glimmer-1.5-metal` (BF16) | Improvement |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (6-prompt median)** | 6.25 tokens/s | **92.9 tokens/s** (132.2 peak) | **14.9× median / 21.1× peak** |
| **Single-User Hardest Prompt (prose)** | 6.20 tokens/s | **42.9 tokens/s** | **6.9× faster** |
| **Single-User Creative (temp 0.6 / 1.0)** | 6.36 / 6.38 tokens/s | **93.7 / 88.2 tokens/s** (135.1 peak) | **14.7× / 13.8× faster** (exact lossless sampling) |
| **Code & File Editing (prompt-lookup)** | 6.31 tokens/s (6.19 e2e) | **395.8 tokens/s** (315.7 end-to-end) | **62.7× faster** decode (**51.0×** e2e), 100% exact |
| **8 / 32 Simultaneous Users (combined)** | 99.1 / 386.2 tokens/s (91.8 / 312.2 e2e) | **405.6 / 864.8 tokens/s** | **4.1× / 2.2× faster**, **100% bit-exact** parity |
| **64 Simultaneous Users (deterministic)** | 495.4 combined (226.9 e2e; 46/64 OK) | **942.3 tokens/s** combined (748.9 end-to-end) | **1.9×** combined / **3.3×** e2e (64/64 exact vs 46/64 OK) |
| **64 Simultaneous Users (temperature 0.6)** | 719.5 combined (305.4 e2e; 64/64 OK) | **910.7 tokens/s** combined (671.6 end-to-end) | **+27%** combined / **2.2×** end-to-end |
| **4K / 16K Cold Prompt Reading** | 1,490 / 1,979 tokens/s *(1,805 / 1,930 HTTP)* | **2,146 / 2,090 tokens/s** (2,388 suite) | **+44% faster** at 4K (3/3 16K needle) |
| **4K / 16K Repeat Prompt Latency** | 320.7 / 323.3 ms exact (2,213 / 7,476 ms tail) | **1.9 ms / 2.9 ms** exact (**167.4 / 184.4 ms** tail-edit) | **169× / 111×** exact (**13.2× / 40.5×** tail-edit) |
| **Cold Start / Peak Memory / Swap** | 2.66 s / 52.6 GB | **3.90 s / 54.5 GB / 0 MB swap** | **64 elastic slots**, zero GPU errors |

## Quality & Accuracy (gBench)

Evaluated live over HTTP with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **59.6%** raw overall | **64.2%** nuanced adjusted (+4.7)
- **Standout Suites:** `gsm8k` **100.0%**, `seal_tools` **91.4%**, `mmlu_redux` **90.0%**, `amc_aime` **80.0%**
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **Untouched 16-Bit Precision at Over 90–130 tokens/s:** Runs Meta's dense 30B model in full 16-bit precision (`BF16`) with verified 5/5 exact top-5 logit ranking against `mlx-lm`, transforming stock **6.25 tokens/s** generation into **92.9 tokens/s** median and **132.2 tokens/s** peak.
- **100% Bit-Exact Scaling Up to 64 Simultaneous Users:** Serves 64 simultaneous streaming users at **942.3 tokens/s** combined throughput (and up to **1,060 tokens/s** on the 6-prompt suite) inside a flat **54.5 GB** memory footprint, with every single concurrent stream producing bit-for-bit identical deterministic output to single-user generation.
- **Instant Exact-Repeat & Multi-Turn Sliding-Window Caching:** Responds to repeated 4K and 16K prompts in **1.9–2.9 ms** and preserves exact sliding-window ring wraps on multi-turn conversations past 7K tokens (**179.8 ms** follow-up latency).
- **Native OpenAI & Anthropic APIs with Zero Full-Xcode Requirement:** Supports OpenAI `/v1/chat/completions`, `/v1/completions`, and Anthropic `/v1/messages` (streaming and non-streaming) with Meta's native reasoning channels (`reasoning_effort: low|medium|high|xhigh`) and automatic runtime Metal 4.1 shader compilation.

## How We Achieved These Improvements

- **Roofline-Saturating Apple M5 Matrix & Memory Kernels:** Built swizzled 16-bit Apple Metal 4.1 matrix multiplication kernels that share loaded weight tiles across workgroups in the M5 Ultra's on-chip cache, sustaining over **95%** of the chip's theoretical peak matrix-compute throughput during prompt reading and **95%** of its 990.7 GB/s unified memory bandwidth during decode.
- **Bit-Exact `DFlash2` Speculative Trees & Cross-Slot Packing:** Runs Meta's 5-layer `DFlash2` block-diffusion drafter in fast 4-bit tiles (while keeping its dynamic-convolution hypernetwork in full 16-bit precision) and builds adaptive speculative "caterpillar" verification trees verified in one target pass. Uniform split-reduction ordering across batch sizes from 1 to 256 guarantees **100% bit-exact** parity from 1 up to 64 concurrent users.
- **Elastic 64-Slot Conversation Memory Pool at Zero Extra Memory:** Maps up to 64 concurrent user slots (64 × 4K, 32 × 8K, 16 × 16K, or 8 × 32K) into a single **3.5 GB** contiguous global memory cap with lazy GPU demand faulting, keeping cold and peak memory completely flat at **54.5 GB** with zero swap growth.
- **Escalating Prompt-Lookup Decoding & Sub-Prefix Caching:** Accelerates verbatim code and text editing up to **395.8 tokens/s** via longest-suffix prompt matching (escalating up to 127 tokens per verification step). A 4-worker sticky tokenizer pool with two-level paragraph-boundary caching pairs with zero-copy live-slot reuse to slash tail-edit latencies by **12×–45×** and exact-repeat latencies to **1.9–2.9 ms**.
- **Zero-Bubble GPU Event Chaining & Native C++20 Server:** Uses Apple Metal 4.1 GPU-side event chaining to overlap conversation-memory commits and draft-model context updates without CPU stalls, running entirely inside a native C++20 HTTP server with no Python on the decode path.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a structured engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Guides Apple M5 Ultra roofline analysis, stock `mlx-lm` baseline benchmarking, noise-controlled A/B experiments, and strict live HTTP accuracy verification across single-user, multi-user, and 16K long-context tests.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges incremental plateaus to unlock structural improvements — including cross-slot caterpillar speculative trees, zero-extra-RAM elastic 64-slot memory pooling, and unified bit-exact multi-user matrix kernels.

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

# 3. Start the server on port 8128 (auto-detects weights in ~/models/meta-models/)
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
