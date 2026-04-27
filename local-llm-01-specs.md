# local-llm-01 — Hardware & Inference Engine Specification

> Generated: 2026-04-27 | Host: `100.114.246.68` | User: `huydq`

---

## Hardware

### CPU

| Field | Value |
|---|---|
| Model | Intel Xeon E5-2680 v4 @ 2.40 GHz |
| Architecture | x86\_64 |
| Cores / Threads | 14 cores / 28 threads (1 socket, 2 threads/core) |
| Max Boost Clock | 3.3 GHz |
| L1d / L1i Cache | 448 KiB × 14 |
| L2 Cache | 3.5 MiB × 14 |
| L3 Cache | 35 MiB (shared) |
| Instruction Extensions | AVX2, FMA, AES, SSE4.2 |
| Virtualization | VT-x |
| NUMA Nodes | 1 (CPU 0–27) |

### Memory

| Field | Value |
|---|---|
| Total RAM | 62 GiB |
| Used | 5.7 GiB |
| Available | 56 GiB |
| buff/cache | 57 GiB |
| Swap | 8 GiB (256 KiB used) |

### Storage

| Mount | Filesystem | Size | Used | Free | Use% |
|---|---|---|---|---|---|
| `/` | `/dev/mapper/ubuntu--vg-ubuntu--lv` | 466 G | 324 G | 123 G | 73% |
| `/boot` | `/dev/sda2` | 2.0 G | 201 M | 1.6 G | 11% |
| `/boot/efi` | `/dev/sda1` | 1.1 G | 6.2 M | 1.1 G | 1% |
| `/dev/shm` | tmpfs | 32 G | 0 | 32 G | 0% |

### GPUs

| Index | Model | VRAM | PCIe Link | Temp | Power |
|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 3090 | 24 GiB | Gen3 × 16 | 48 °C | 117 W / 350 W |
| 1 | NVIDIA GeForce RTX 3090 | 24 GiB | Gen3 × 16 | 38 °C | 100 W / 350 W |

**Total VRAM:** 48 GiB  
**NVLink:** Not active (PHB topology — GPUs connected through PCIe Host Bridge)  
**NVIDIA Driver:** 590.48.01  
**Driver max CUDA support:** 13.1 (per `nvidia-smi`)  
**System nvcc (Ubuntu apt):** 12.0 — unused by inference engines  
**CUDA (vLLM stable & nightly):** 13.0 (PyTorch 2.10/2.11+cu130, bundled)  
**CUDA (SGLang):** 12.8 (PyTorch 2.9.1+cu128, bundled)

### Operating System

| Field | Value |
|---|---|
| OS | Ubuntu 24.04.4 LTS (Noble Numbat) |
| Kernel | 6.8.0-110-generic (x86\_64, PREEMPT\_DYNAMIC) |
| Python (system) | 3.12.3 |

---

## Inference Engines

### 1. llama-swap (Model Router — Active Service)

| Field | Value |
|---|---|
| Binary | `/usr/local/bin/llama-swap` |
| Config | `/opt/llama-swap/config.yaml` |
| Systemd service | `llama-swap.service` — **enabled, running** |
| Listening port | `0.0.0.0:8888` |
| Upstream port | `0.0.0.0:8080` (forwarded to active model) |
| Current memory usage | 40.2 GiB (peak) |
| Uptime (at report time) | ~1h 35 min |
| Source | `/home/huydq/llama-swap/` (Go module `github.com/mostlygeek/llama-swap`, Go 1.26.1) |

**Active process at report time:**
```
llama-swap --config /opt/llama-swap/config.yaml --listen 0.0.0.0:8888
└── llama-server (turboquant) --model qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q8_0.gguf --ctx-size 262144
```

**llama-swap features in use:**
- `sendLoadingState: true` — streams loading status into reasoning field
- `logToStdout: "proxy"` — proxy-level logs only
- `healthCheckTimeout: 600 s`
- OpenRouter peer integration (ZDR enforced)
- Model groups with exclusive swap

---

### 2. llama-cpp-turboquant (Custom llama.cpp Fork — Primary Backend)

| Field | Value |
|---|---|
| Path | `/home/huydq/llama-cpp-turboquant/` |
| Last commit | `627ebbc6e` — Vulkan Turbo3 April fix |
| Binary | `/home/huydq/llama-cpp-turboquant/build/bin/llama-server` |
| Key feature | `--cache-type-v turbo3` — proprietary fast KV-cache compression |
| Standard KV-K | `q8_0` |

**Used for:** `qwen3.6-35b-moe` (currently preloaded), `qwen3.6-27b`  
**Additional variant:** `/home/huydq/llama-cpp-turboquant-cuda/` (CUDA-specific build, commit `627ebbc6e`)

---

### 3. llama.cpp (Upstream / Standard Build)

| Field | Value |
|---|---|
| Path | `/home/huydq/llama.cpp/` |
| Last commit | `98dc1418e` — spec: fix vocab compat checks |
| Binary | `/home/huydq/llama.cpp/build/bin/llama-server` |
| GGML version | `0.10.0` (libggml-base.so) |
| llama.so version | `0.0.8932` |
| Backends | CPU, CUDA, base |

**Used for:** `gemma-4-31b`, `gemma-4-26b-moe`; ngram speculative decoding server

---

### 4. vLLM — Stable

| Field | Value |
|---|---|
| Version | **0.17.1** |
| Virtualenv | `/home/huydq/vllm/.venv/` |
| Python | 3.12.3 |

---

### 5. vLLM — Nightly / dflash (Active for AWQ)

| Field | Value |
|---|---|
| Version | **0.19.1rc1.dev135+ged2f282bc** |
| Virtualenv | `/home/huydq/vllm-dflash/` |
| Python | 3.12.3 |
| Tensor Parallelism | TP=2 |
| Max context (AWQ) | 131,072 tokens |
| GPU memory utilization | 0.90 |
| Tool call parser | Hermes |
| Serve script | `~/run-qwen36-27b-awq.sh` |

**Note:** Used exclusively for AWQ models in `compressed-tensors` format. SGLang 0.5.10 is **incompatible** with this AWQ format.

---

### 6. SGLang

| Field | Value |
|---|---|
| Version | **0.5.10.post1** |
| Virtualenv | `/home/huydq/.venv/` |
| Python | 3.13.12 |
| Tensor Parallelism | TP=2 |
| Max context | 32,768 tokens |
| mem-fraction-static | 0.85 |
| Serve port | 30000 |
| Benchmark script | `~/run-bench-awq-sglang.sh` |

**Limitation:** Incompatible with compressed-tensors AWQ format (vLLM internal). Used for standard HuggingFace-format models only.

---

### 7. Ollama

| Status | Installed (binary present, not in PATH), no running processes |
|---|---|
| Data dir | `/home/huydq/.ollama/models/` |

---

### 8. llm-server (Custom Binary)

| Field | Value |
|---|---|
| Version | v2.0.0 |
| Binary | `/home/huydq/llm-server/llm-server` |
| Path | `/home/huydq/llm-server/` |
| Size | 64 KB |

---

## Loaded Models

All models reside in `/home/huydq/models/`.

| Model ID | Format | Size | Engine | Context | Quant | Notes |
|---|---|---|---|---|---|---|
| `qwen3.6-35b-moe` | GGUF | 61 G | turboquant | 256k | Q8\_0 | MoE, vision (mmproj), **currently loaded**, KV: q8K/turbo3V |
| `qwen3.6-27b` | GGUF | 35 G | turboquant | 128k | Q8\_K\_XL | Dense, vision (mmproj), ngram speculative (2.5× speedup), thinking off |
| `gemma-4-31b` | GGUF | 18 G | llama.cpp | 256k | Q4\_K\_M | |
| `gemma-4-26b-moe` | GGUF | 44 G | llama.cpp | 256k | Q8\_K\_XL | MoE, vision (mmproj BF16) |
| `qwen3.6-27B-AWQ-INT4` | AWQ (compressed-tensors) | 20 G | vLLM dflash | 131k | INT4 | TP=2, vLLM only |
| `Qwen3.6-27B-FP8` | HuggingFace | 14 G | vLLM / SGLang | — | FP8 | Downloading in progress at report time |
| `Qwen3.6-27B-BF16` | HuggingFace | 35 G | vLLM / SGLang | — | BF16 | Full precision |

---

## llama-swap Model Groups & Routing

```
llama-swap (0.0.0.0:8888)
├── Group: qwen-models  [swap=true, exclusive=true]
│   ├── qwen3.6-35b-moe   (aliases: qwen-35b, default)  ← preloaded on startup
│   └── qwen3.6-27b        (alias: qwen-27b)
│
├── Group: gemma-models  [swap=true, exclusive=true]
│   ├── gemma-4-31b        (alias: gemma-31b)
│   └── gemma-4-26b-moe   (aliases: gemma-26b, gemma)
│
└── Peer: openrouter (https://openrouter.ai/api, ZDR enforced)
    ├── meta-llama/llama-3.1-8b-instruct
    ├── qwen/qwen3-235b-a22b-2507
    ├── deepseek/deepseek-v3.2
    └── google/gemma-3-27b-it
```

---

## Server Macros (llama-swap config)

| Macro | Backend Binary | KV-K | KV-V | Flash Attn | Batch | uBatch |
|---|---|---|---|---|---|---|
| `llama-server` | llama.cpp | q4\_0 | q4\_0 | on | 2048 | 512 |
| `turboquant-server` | llama-cpp-turboquant | q8\_0 | turbo3 | on | 2048 | 512 |
| `ngram-server` | llama.cpp | q8\_0 | q8\_0 | on | 2048 | 512 |

All macros use: `--jinja`, `--threads 14`, `--defrag-thold 0.1`, `--parallel 1`, `--gpu-layers 99`

---

## Network Ports

| Port | Process | Interface |
|---|---|---|
| 8888 | llama-swap (router) | `0.0.0.0` |
| 8080 | llama-server (active model upstream) | `0.0.0.0` |
| 22 | SSH | `0.0.0.0` / `[::]` |

---

## Additional Software

| Tool | Version / Notes |
|---|---|
| CUDA (vLLM) | 13.0 (PyTorch cu130, bundled) |
| CUDA (SGLang) | 12.8 (PyTorch cu128, bundled) |
| CUDA (system nvcc) | 12.0 (Ubuntu apt `nvidia-cuda-toolkit`, unused by engines) |
| NVIDIA Driver | 590.48.01 |
| Docker | Installed, no running containers |
| Go | Installed (`~/go/`) |
| Rust / Cargo | Installed (`~/.cargo/`, `~/.rustup/`) |
| NVM | Installed (`~/.nvm/`) |
| Triton | `~/.triton/` |
| FlashInfer | `~/.cache/flashinfer/` |
| Unsloth | `~/.unsloth/` |
| HuggingFace CLI | `~/.hf-cli/` |
