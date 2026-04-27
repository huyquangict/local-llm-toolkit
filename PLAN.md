# local-llm-toolkit — Implementation Plan

## Target Host

| Field | Value |
|---|---|
| SSH alias | `local-llm-01` |
| IP | `100.114.246.68` |
| User | `huydq` |
| OS | Ubuntu 24.04.4 LTS |
| CPU | Intel Xeon E5-2680 v4 · 14c/28t · 3.3 GHz boost |
| RAM | 62 GiB |
| GPU | 2× NVIDIA RTX 3090 · 24 GiB each · 48 GiB total (PCIe, no NVLink) |

---

## Stack

| Layer | Choice | Reason |
|---|---|---|
| Language | Python 3.12+ | HuggingFace ecosystem, gguf lib, all existing bench scripts |
| Dependency mgr | `uv` | Already installed on local-llm-01 (`~/.config/uv`) |
| CLI framework | `typer` | Type-safe, auto-help generation |
| Terminal UI | `rich` | Tables, live panels, progress bars |
| HTTP client | `httpx` | Async-native, used for engine health + GitHub API |
| HF downloads | `huggingface_hub` | Resume support, token auth, glob filtering |
| GGUF parsing | `gguf` | llama.cpp official Python package |
| Config models | `pydantic` v2 | llama-swap YAML schema validation |
| YAML I/O | `pyyaml` | llama-swap config read/write |
| Entry point | `toolkit = "toolkit.cli:app"` | `uv tool install .` → global `toolkit` command |

---

## Project Structure

```
local-llm-toolkit/
├── pyproject.toml
├── PLAN.md
├── local-llm-01-specs.md
└── toolkit/
    ├── cli.py                      # root typer app, registers all sub-apps
    ├── commands/
    │   ├── download.py             ✅ implemented
    │   ├── versions.py             ✅ implemented
    │   ├── info.py                 ✅ implemented
    │   ├── status.py               ✅ implemented
    │   ├── bench.py                🔲 stub
    │   ├── config.py               🔲 stub
    │   ├── models.py               🔲 stub
    │   ├── plan.py                 🔲 stub
    │   └── quantize.py             🔲 stub
    ├── engines/
    │   ├── base.py                 ✅ abstract Engine class
    │   ├── llamacpp.py             🔲 stub
    │   ├── turboquant.py           🔲 stub
    │   ├── vllm.py                 🔲 stub
    │   └── sglang.py               🔲 stub
    ├── model/
    │   ├── detector.py             ✅ implemented
    │   ├── gguf_meta.py            ✅ implemented
    │   └── vram.py                 ✅ implemented
    └── util/
        ├── github.py               ✅ implemented
        ├── gpu.py                  ✅ implemented
        └── llamaswap.py            🔲 stub
```

---

## Commands

### ✅ Phase 1 — Complete (4 / 9 commands)

#### `toolkit download` — HuggingFace model download
- Runs `huggingface-cli download` **on remote host** via SSH
- Streams stdout/stderr back in real time via `rich.live.Live`
- Pre-flight: SSH connectivity check, HF CLI detection, disk space guard (abort <5 GB, warn <20 GB)
- Flags: `--filename`, `--filter` (glob), `--revision`, `--dest`, `--dry-run`
- Default destination: `/home/huydq/models/`

#### `toolkit versions` — Engine version checker
- Fetches installed versions via SSH subprocess per engine
- Fetches latest releases from GitHub API concurrently (`asyncio.gather`)
- `GITHUB_TOKEN` env var support for higher rate limits
- Color-coded status: `✓ up to date` / `↑ update available` / `↑↑ major update` / `commit-based`
- Engines tracked: llama-swap, llama.cpp, llama-cpp-turboquant, vLLM stable, vLLM nightly, SGLang
- Flags: `[engine]`, `--json`

**Current version state:**

| Engine | Installed | Latest | Status |
|---|---|---|---|
| llama-swap | (runtime detect) | (GitHub) | — |
| llama.cpp | `98dc1418e` | `b5xxx` | commit-based |
| llama-cpp-turboquant | `627ebbc6e` | — | commit-based |
| vLLM stable | `0.17.1` | `0.19.1` | ↑ 2 minor behind |
| vLLM nightly | `0.19.1rc1.dev135` | `0.20.0-pre` | ↑ |
| SGLang | `0.5.10.post1` | `0.5.10.post1` | ✓ |

#### `toolkit info` — Model inspector
- Detects format: GGUF / AWQ compressed-tensors / FP8 / BF16 safetensors
- Parses GGUF metadata via `gguf.GGUFReader` (local or remote via SSH inline script)
- VRAM estimation: weights + KV cache + overhead across 4k / 32k / 128k context lengths
- Three rich panels: Model Metadata · VRAM Estimates · Engine Compatibility
- Flags: `--ctx-len`, `--kv-dtype`, `--remote`, `--json`

**Engine compatibility matrix:**

| Format | llama.cpp | turboquant | vLLM | SGLang |
|---|---|---|---|---|
| GGUF | ✓ | ✓ preferred | ✗ | ✗ |
| AWQ compressed-tensors | ✗ | ✗ | ✓ only | ✗ |
| FP8 safetensors | ✗ | ✗ | ✓ | ✓ |
| BF16 safetensors | ✗ | ✗ | ✓ | ✓ |

#### `toolkit status` — Live engine & GPU dashboard
- Checks health of all inference endpoints concurrently (`asyncio.gather`)
  - llama-swap `:8888`, llama-server `:8080`, vLLM `:8000/:8001`, SGLang `:30000`
- Fetches active model from `GET /api/ps` → fallback `GET /v1/models`
- GPU stats via `nvidia-smi` over SSH (16 fields per GPU)
- System stats: RAM + disk via SSH one-liner
- `rich.layout.Layout`: header · engines panel · GPU panel · active model · system
- VRAM bar: `████░░░░░` with green/yellow/red threshold coloring
- Flags: `--watch` (live refresh), `--interval`, `--json`

---

### 🔲 Phase 2 — Pending (5 / 9 commands)

#### `toolkit bench` — Benchmark engine *(complex)*
- Auto-detect model format → suggest compatible engines
- Start target engine, wait for health, run benchmark, tear down
- Metrics: TTFT, decode tok/s, prefill tok/s, p50/p95/p99 latency
- Context sweep: 4k, 8k, 32k, 128k
- Concurrency sweep: 1, 4, 8 parallel requests
- Export: JSON + Markdown table
- Cross-engine comparison mode (`--compare results/a.json results/b.json`)
- Flags: `--engines`, `--prompt-tokens`, `--output-tokens`, `--runs`, `--warmup`, `--json`
- Dependencies: engine implementations in `engines/` layer

#### `toolkit config` — llama-swap config manager
Subcommands: `list` · `add` · `remove` · `validate` · `reload`
- Read/write `/opt/llama-swap/config.yaml` on remote host via SSH
- Implement `util/llamaswap.py`: `LlamaSwapConfig.load()`, `.save()`, `.add_model()`, `.remove_model()`, `.validate()`, `.reload()`
- `add`: auto-generate optimal flags from model format + VRAM budget
  - GGUF MoE → turboquant server + `--cache-type-v turbo3`
  - GGUF dense → ngram-server or llama-server
  - Context auto-sized to max that fits in 48 GiB
- `validate`: parse YAML + check binary paths exist + schema check
- `reload`: `POST http://local-llm-01:8888/reload`

#### `toolkit models` — Local model management
Subcommands: `list` · `rm` · `verify` · `search`
- `list`: SSH + `find /home/huydq/models -maxdepth 2` with size, format (via detector), last-modified
- `rm`: confirmation prompt showing freed space; refuses if model is currently loaded in llama-swap
- `verify`: SSH + re-check file integrity (size vs HF metadata)
- `search`: query HuggingFace API with filters (GGUF, quant, model size range, task)

#### `toolkit plan` — VRAM budget planner
- Given model(s) + context length → calculate total VRAM requirement
- Show per-component breakdown: weights / KV cache / overhead
- Multi-GPU split: can model fit on one 3090 (24 GiB) or needs both (48 GiB)?
- Swap cost: estimate load time from NVMe (file size / ~2 GB/s sequential)
- Context ceiling: what is the maximum ctx that fits for each model?
- Flags: `--models`, `--total-vram` (default 48 GiB), `--gpus` (default 2), `--ctx-len`, `--kv-dtype`, `--concurrent`, `--json`

#### `toolkit quantize` — Quantization wrapper
- Wrapper around `llama-quantize` from llama.cpp or turboquant build (on remote)
- Show quant options table with estimated VRAM / quality tradeoff before running
- Streams remote output in real time (same pattern as `download`)
- Post-quant: optional quick perplexity spot-check
- Flags: `--type` (default `Q4_K_M`), `--output`, `--engine` (llamacpp/turboquant), `--imatrix`, `--threads`, `--dry-run`

---

## Supporting Layer — Pending

| Module | Status | Needed by |
|---|---|---|
| `engines/llamacpp.py` | 🔲 stub | `bench`, `config add` |
| `engines/turboquant.py` | 🔲 stub | `bench`, `config add` |
| `engines/vllm.py` | 🔲 stub | `bench` |
| `engines/sglang.py` | 🔲 stub | `bench` |
| `util/llamaswap.py` | 🔲 stub | `config`, `models rm` (check active model) |

---

## Models on Disk

| Path | Size | Format | Quant | Engine |
|---|---|---|---|---|
| `qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q8_0.gguf` | 61 G | GGUF MoE | Q8_0 | turboquant (active) |
| `qwen3.6-27B/Qwen3.6-27B-UD-Q8_K_XL.gguf` | 35 G | GGUF dense | Q8_K_XL | turboquant |
| `gemma-4-26B-A4B/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` | 44 G | GGUF MoE | Q8_K_XL | llama.cpp |
| `gemma-4-31B/gemma-4-31B-it-Q4_K_M.gguf` | 18 G | GGUF dense | Q4_K_M | llama.cpp |
| `qwen3.6-27B-AWQ-INT4/` | 20 G | AWQ compressed-tensors | INT4 | vLLM only |
| `Qwen3.6-27B-FP8/` | 14 G | FP8 safetensors | FP8 | vLLM / SGLang |
| `Qwen3.6-27B-BF16/` | 35 G | BF16 safetensors | BF16 | vLLM / SGLang |

---

## Git Log

```
b8c481c feat(info): implement model inspector with GGUF parsing and VRAM estimation
aebb091 feat(status): implement live GPU and engine status dashboard
0987308 feat(download): implement HuggingFace model download via SSH streaming
0fd99e0 feat(versions): implement version checker with GitHub release comparison
b784c1f feat: scaffold project structure with all command stubs
a62f0f6 chore: init repo with local-llm-01 hardware & engine specs
```

---

## Progress

```
Phase 1  ████████████████████  100%  (4/4 commands)
Phase 2  ░░░░░░░░░░░░░░░░░░░░    0%  (0/5 commands)
Engines  ░░░░░░░░░░░░░░░░░░░░    0%  (0/4 engine impls)
Overall  ████████░░░░░░░░░░░░   44%  (8/18 modules)
```
