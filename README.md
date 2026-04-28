# local-llm-toolkit

A CLI toolkit for managing local LLM inference servers running multiple engines across NVIDIA GPUs. Runs entirely on the local machine — no SSH required.

## Target Hardware

| | |
|---|---|
| GPU | 2× NVIDIA RTX 3090 · 48 GiB VRAM total |
| CPU | Intel Xeon E5-2680 v4 · 28 threads |
| RAM | 62 GiB |
| OS | Ubuntu 24.04 LTS |

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```bash
# Install globally
uv tool install .

# Or run without installing
uv run toolkit --help
```

## Commands

```
toolkit download    Download a model from HuggingFace Hub
toolkit versions     Check installed engine versions vs latest GitHub releases
toolkit info         Inspect model metadata and estimate VRAM requirements
toolkit status       Live GPU and engine status dashboard
toolkit bench        Benchmark a model across inference engines
toolkit config       Manage the llama-swap configuration
toolkit models       Manage local model files
toolkit plan         Plan VRAM budget across available GPUs
toolkit quantize     Quantize a model using llama.cpp or turboquant
```

---

## Usage

### `toolkit download`

Downloads a model from HuggingFace and stores it locally.

```bash
# Download a specific GGUF file
toolkit download Qwen/Qwen3.6-27B-GGUF --filter "*Q8_K_XL*"

# Download full repo to custom destination
toolkit download Qwen/Qwen3.6-27B-FP8 --dest /data/models

# Preview without downloading
toolkit download bartowski/gemma-3-27B-GGUF --filter "*Q4_K_M*" --dry-run
```

### `toolkit versions`

Checks all inference engine versions against the latest GitHub releases.

```bash
toolkit versions           # check all engines
toolkit versions sglang    # check a specific engine
toolkit versions --json    # machine-readable output
```

Engines tracked: `llama-swap` · `llama.cpp` · `llama-cpp-turboquant` · `vLLM (stable)` · `vLLM (nightly)` · `SGLang`

### `toolkit info`

Parses GGUF metadata and estimates VRAM usage at different context lengths.

```bash
toolkit info /home/huydq/models/qwen3.6-27B/Qwen3.6-27B-UD-Q8_K_XL.gguf
toolkit info /home/huydq/models/qwen3.6-27B --ctx-len 131072 --kv-dtype int8
toolkit info /home/huydq/models/qwen3.6-27B-AWQ-INT4 --json
```

Output includes model metadata, VRAM estimates at 4k/32k/128k context, and engine compatibility.

### `toolkit status`

Live dashboard showing all running engines and GPU stats.

```bash
toolkit status              # one-shot snapshot
toolkit status --watch      # refresh every 2 seconds
toolkit status --json       # JSON output
```

### `toolkit bench`

Benchmarks a model across compatible engines. Measures TTFT, decode tok/s (p50/p95).

```bash
# Benchmark with all compatible engines
toolkit bench /home/huydq/models/qwen3.6-27B

# Benchmark specific engines at multiple context lengths
toolkit bench /home/huydq/models/qwen3.6-27B \
  --engines llamacpp,turboquant \
  --ctx 4096,32768,131072 \
  --output results/qwen27b.json

# Compare two benchmark result files
toolkit bench --compare results/llamacpp.json,results/turboquant.json
```

Engine auto-selection by model format:

| Format | Engines tried |
|---|---|
| GGUF | turboquant (preferred) · llama.cpp |
| AWQ compressed-tensors | vLLM nightly |
| FP8 / BF16 safetensors | vLLM nightly · SGLang |

### `toolkit config`

Manages the local llama-swap configuration at `/opt/llama-swap/config.yaml`.

```bash
toolkit config list                          # show all models in config
toolkit config list --format yaml            # raw YAML output

toolkit config add my-model \
  --path /home/huydq/models/my-model.gguf \
  --engine turboquant \
  --ctx-len 131072

toolkit config remove my-model              # with confirmation prompt
toolkit config remove my-model --yes        # skip confirmation

toolkit config validate                     # schema check
toolkit config validate --strict            # also verify file paths exist

toolkit config reload                       # POST /reload to llama-swap
```

### `toolkit models`

```bash
toolkit models list                         # all models with size and format
toolkit models list --sort-by size          # sorted by size descending
toolkit models list qwen                    # filter by name pattern

toolkit models rm Qwen3.6-27B-BF16         # with confirmation + active-model guard
toolkit models rm Qwen3.6-27B-BF16 --yes   # skip confirmation

toolkit models verify                       # check all models are readable
toolkit models verify Qwen3.6-27B-UD-Q8_K_XL.gguf --checksum  # SHA256 (slow)

toolkit models search "qwen 27b"            # search HuggingFace Hub
toolkit models search "gemma gguf" --gguf --sort downloads
```

### `toolkit plan`

Estimates VRAM requirements and finds the maximum context length that fits in the 48 GiB budget.

```bash
# Plan all models in llama-swap config
toolkit plan

# Plan specific models at a given context length
toolkit plan --models qwen3.6-35B-A3B-Q8_0.gguf,Qwen3.6-27B-UD-Q8_K_XL.gguf \
  --ctx-len 131072 --kv-dtype int8

# Check if two models fit concurrently
toolkit plan --concurrent 2 --json
```

### `toolkit quantize`

Runs `llama-quantize` locally, streaming output in real time.

```bash
toolkit quantize /home/huydq/models/Qwen3.6-27B-BF16-F16.gguf --type Q4_K_M
toolkit quantize /home/huydq/models/model.gguf --type IQ4_XS --imatrix imatrix.dat
toolkit quantize /home/huydq/models/model.gguf --engine turboquant --dry-run
```

Always shows a quant options table (BPW · estimated size · quality) before running.

---

## Supported Engines

| Engine | Format | Port | Notes |
|---|---|---|---|
| llama-cpp-turboquant | GGUF | 8081 | Preferred for GGUF; `--cache-type-v turbo3` |
| llama.cpp | GGUF | 8080 | Standard build; ngram speculative decoding |
| vLLM (nightly `0.19.1rc1`) | AWQ / FP8 / BF16 | 8001 | Required for AWQ compressed-tensors |
| vLLM (stable `0.17.1`) | FP8 / BF16 | 8000 | |
| SGLang (`0.5.10`) | FP8 / BF16 | 30000 | Incompatible with AWQ compressed-tensors |

> **Note:** AWQ `compressed-tensors` format (vLLM internal) is incompatible with SGLang 0.5.10.

---

## Environment

### Configuration

All paths and endpoints are configurable via environment variables:

| Variable | Default | Description |
|---|---|---|
| `TOOLKIT_MODELS_DIR` | `~/models` | Local model storage directory |
| `TOOLKIT_LLAMA_SWAP_API` | `http://localhost:8888` | llama-swap HTTP API base URL |
| `TOOLKIT_LLAMA_SWAP_CONFIG` | `/opt/llama-swap/config.yaml` | Path to llama-swap YAML config |
| `TOOLKIT_DOWNLOADS_DIR` | `~/models/downloads` | Download destination for new models |
| `TOOLKIT_BENCH_RESULTS_DIR` | `~/.toolkit/benchmarks` | Directory for benchmark result files |
| `GITHUB_TOKEN` | — | Increases GitHub API rate limits for `toolkit versions` |

```bash
export TOOLKIT_MODELS_DIR=/data/models
export TOOLKIT_LLAMA_SWAP_API=http://localhost:8888
export GITHUB_TOKEN=ghp_...
toolkit versions
```

### Config File

Toolkit also searches for a `toolkit.toml` config file (YAML/TOML) in:

1. `~/.toolkit.toml`
2. `./toolkit.toml`
3. `./.toolkit.toml`

Environment variables take precedence over config file values.

---

## Project Layout

```
toolkit/
├── cli.py              # root typer app
├── commands/           # one file per CLI command
├── engines/            # engine lifecycle (start / stop / health / is_compatible)
├── model/              # GGUF metadata parser, format detector, VRAM estimator
└── util/               # GitHub API, nvidia-smi, llama-swap config client
```