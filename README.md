# vllm-xpu-kernels

A [vLLM](https://github.com/vllm-project/vllm) component that provides optimized custom kernels for Intel GPUs (XPU) to accelerate LLM inference.

## Table of Contents

- [About](#about)
- [Supported Kernels](#supported-kernels)
- [Requirements](#requirements)
- [Getting Started](#getting-started)
  - [How It Works](#how-it-works)
  - [Installation](#installation)
  - [Build from Source](#build-from-source)
  - [Build Options](#build-options)
  - [Using with vLLM](#using-with-vllm)
  - [Kernel Configuration](#kernel-configuration)
- [Testing](#testing)
- [Benchmarks](#benchmarks)
- [License](#license)

---

## About

vLLM defines and implements many custom Torch ops and kernels. This repository provides custom implementations for the Intel XPU (GPU) backend, enabling high-throughput LLM inference on Intel hardware.

Kernels are written in SYCL/DPC++ and leverage [oneDNN](https://github.com/oneapi-src/oneDNN) for deep learning primitives. The library follows the PyTorch custom op registration and dispatch pattern — importing it at startup registers all ops for seamless use within vLLM.

## Supported Kernels

| Category | Operations |
|---|---|
| **Normalization** | RMS norm, fused add-RMS norm, layer norm |
| **Activation** | SiLU-and-mul, mul-and-SiLU, GeLU (fast/new/quick/tanh), SwigluOAI, SituGLU |
| **Attention** | Flash attention (variable-length), GDN attention, XE2 attention variants |
| **KV Cache** | Paged cache gather, CUDA-aligned page-wise context-parallel cache gather with token-level sequence offsets and aligned 16-byte copies (`_C_cache_ops.cp_gather_cache`) |
| **Positional Encoding** | Rotary embedding (NeoX and GPT-J styles), DeepSeek scaling RoPE |
| **Mixture of Experts** | TopK scoring (softmax/sigmoid), grouped TopK, fused grouped TopK; MoE align sum, MoE gather, expert remapping |
| **LoRA** | LoRA operator support |
| **Quantization** | FP8, MxFP4 quantization and GEMM |
| **GEMM** | Grouped GEMM |
| **Misc** | TopK per row, memory utilities |

## Requirements

- **Python**: 3.12
- **PyTorch**: 2.16.0+xpu (from `https://download.pytorch.org/whl/xpu`)
- **Intel OMIX**: 0.5, including the oneAPI 2026.2 DPC++ compiler
  ([installation guide](https://dgpu-docs.intel.com/installation-guides/installing-omix.html))
- **CMake**: ≥ 3.26
- **Ninja** build system

## Getting Started

### How It Works

vLLM calls `import vllm_xpu_kernels._C` at startup, which registers all custom ops into the PyTorch dispatcher. From that point on, XPU ops are dispatched automatically whenever vLLM runs on Intel GPU hardware — no additional code changes are required in vLLM itself.

### Installation

With a compatible PyTorch XPU installation already available, install the published package from PyPI into your active environment:

```bash
pip install --upgrade vllm-xpu-kernels
```

To pin a specific release, for example:

```bash
pip install "vllm-xpu-kernels==0.1.15.4"
```

For Release-hosted wheels and the GitHub Pages package index, see
[Wheel publishing and installation](WHEEL_RELEASES.md). The guide covers
multiple binaries per release, Pages setup (no purchased domain required),
pip installation commands, and the isolated [nightly channel](WHEEL_RELEASES.md#nightly-wheels).

### Build from Source

**1. Clone the repository**

Run these commands on the host before building the Docker image or setting up a bare-metal build:

```bash
git clone https://github.com/vllm-project/vllm-xpu-kernels.git
cd vllm-xpu-kernels
```

**2. Prepare Intel OMIX**

- Option 1: Docker Container

  Build the development image using this repository's `Dockerfile.xpu`. Configure proxies as needed for your network.

  ```bash
  # Clone the repository and enter its directory on the host before building the Docker image.

  git clone https://github.com/vllm-project/vllm-xpu-kernels.git
  cd vllm-xpu-kernels
  docker build --no-cache \
               -f ./Dockerfile.xpu \
               -t vllm/vllm-xpu-kernels:latest .
  ```

  Launch the container with the checkout mounted as its working directory:
  
  ```bash
  docker run -it \
             -v /dev/dri/by-path:/dev/dri/by-path \
             -v "$(pwd):/workspace/vllm-xpu-kernels" \
             --device=/dev/dri \
             --ipc=host \
             --workdir /workspace/vllm-xpu-kernels \
             --name vllm-xpu-kernels \
             --entrypoint /bin/bash \
             vllm/vllm-xpu-kernels:latest
  ```

- Option 2: Bare-metal

  Install the `intel-omix-dev` package by following the
  [Intel OMIX installation guide](https://dgpu-docs.intel.com/installation-guides/installing-omix.html).
  It provides the Intel GPU compute driver, DPC++ compiler, and required
  compute libraries as a validated stack.

Initialize the oneAPI environment in the shell where you will build:

```bash
source /opt/intel/oneapi/setvars.sh
```

**3. Install dependencies**

In either environment, install the dependencies from the mounted or cloned repository:

```bash
pip install -r requirements.txt
```

### Build Options

**Development install** (editable, source in current directory):

```bash
pip install --extra-index-url=https://download.pytorch.org/whl/xpu -e . -v
# Faster: skip build isolation if dependencies are already present
pip install --no-build-isolation -e . -v
```

**Standard install** (to site-packages):

```bash
pip install --extra-index-url=https://download.pytorch.org/whl/xpu .
# or
pip install --no-build-isolation .
```

**Build a wheel** (output goes to `dist/`):

```bash
pip wheel --extra-index-url=https://download.pytorch.org/whl/xpu --wheel-dir dist .
# or
pip wheel --no-build-isolation --wheel-dir dist .
```

**Incremental rebuild** (fastest for iterative development):

```bash
python -m build --wheel --no-isolation
```

Compiler caching defaults to `VLLM_COMPILER_CACHE=auto`, which prefers
`sccache`, then `ccache`, when available on `PATH`. Set
`VLLM_COMPILER_CACHE=ccache` or `sccache` to require that tool, or `none` to
disable compiler caching.

**Building with open-source DPC++ (`dpclang`)**:

To build with the open-source `dpclang`/`dpclang++` compiler instead of oneAPI
`icx`/`icpx`, ensure `dpclang` and `dpclang++` are on `PATH` (or under
`CMPLR_ROOT`/`SYCL_ROOT`) and `pkg-config` is installed, then set
`XPU_SYCL_COMPILER=dpclang`:

```bash
XPU_SYCL_COMPILER=dpclang python setup.py install
# or
XPU_SYCL_COMPILER=dpclang pip install --no-build-isolation -e . -v
```

`XPU_SYCL_COMPILER` defaults to `icx`.

**Xe2 validation image (`Dockerfile.dpclang`)**:

Use the paired compiler and Python 3.12 wheels from
[Intel's dpclang CI run](https://github.com/intel/torch-xpu-ops/actions/runs/41099398586).
This run built Torch `2.16.0a0+git9a2d3fd` with dpclang 7.2.0, not the
standard `2.16.0+xpu` release. From the repository root, use an authenticated
GitHub CLI to prepare a separate Docker build context:

```bash
artifacts=$(mktemp -d)
gh run download 41099398586 -R intel/torch-xpu-ops \
    -n dpclang -n Torch-XPU-Wheel-5950-41099398586-1-dpclang -D "$artifacts"
docker build -f Dockerfile.dpclang -t xpu-kernels:dpclang "$artifacts"
```

Keep both artifact directories together for rebuilds. GitHub lists their
expiration as January 28, 2027. Only the download step requires GitHub
authentication; do not pass a token to Docker.

The image includes the compiler, runtime, Xe2 GPU compiler stack, SYCL-TLA,
and a separate Python environment. Do not install `requirements.txt` over
the CI wheels. The standard oneAPI `Dockerfile.xpu` is unchanged.

Run the committed checkout on card 1 without reusing host build artifacts.
`git archive` omits Git metadata, so supply a local package version. The
image uses 32 jobs and the same `chunk_prefill_default.conf` and
`paged_decode_default.conf` presets as [unit-test CI](.github/workflows/ut.yaml)
to reduce Xe2 compile time. FlashAttention is enabled; Xe3p and oneDNN are
disabled. `mini` limits test parameters, not the build.

```bash
git archive HEAD | docker run --rm -i --device=/dev/dri \
    -v /dev/dri/by-path:/dev/dri/by-path:ro --ipc=host \
    -e ZE_AFFINITY_MASK=1 -e VLLM_VERSION_OVERRIDE=0.0.0.dev0 \
    -e XPU_KERNEL_TEST_SCOPE=mini xpu-kernels:dpclang bash -ec '
        tar -x
        python setup.py install
        cp -r tests /tmp/
        cd /tmp
        python -c "import torch, vllm_xpu_kernels._vllm_fa2_C; print(torch.__version__, torch.xpu.get_device_name())"
        fa=tests/flash_attn/test_flash_attn_varlen_func.py
        python -m pytest -q "$fa::test_varlen_with_paged_kv" \
            "$fa::test_decode_with_paged_kv" tests/flash_attn/test_mla_decode.py \
            tests/flash_attn/test_decode_split_heuristic.py tests/test_activation.py \
            tests/test_layernorm.py tests/test_topk.py tests/test_moe_sum.py \
            tests/test_topk_topp_sampler.py
    '
```

The smoke test targets attention shapes available in the CI presets.
Some cases in `tests/flash_attn` require additional kernel variants even
at `mini` scope. To run the whole directory, replace the pytest command
with `python -m pytest -q tests/flash_attn` and add both options below to
`docker run` before the image name. This recompiles the kernels without
rebuilding the image:

```bash
-e VLLM_CHUNK_PREFILL_CONFIG=chunk_prefill_full.conf \
-e VLLM_PAGED_DECODE_CONFIG=paged_decode_full.conf
```

Per-commit wheel CI uses ccache with a persistent, runner-local Docker volume
(`wheel-ccache`) and a 50 GB cache limit. Scheduled nightly wheels and manual
builds with `publish_nightly=true` disable compiler caching. This does not
change caching in the unit-test workflow.
The wheel workflow can also be dispatched on upstream development branches
with `publish_nightly=false` to test builds before merging. Nightly publication
remains restricted to `main`.

### Using with vLLM

After [vLLM RFC#33214](https://github.com/vllm-project/vllm/issues/33214) was completed, vLLM-XPU migrated to a `vllm-xpu-kernels`-based implementation. Installing the latest vLLM for XPU will pull in `vllm-xpu-kernels` automatically as a wheel dependency — no manual integration is required.

### Kernel Configuration

By default, vLLM-XPU compiles kernels for common models (Llama, Qwen, DeepSeek). For customization:

```bash
VLLM_CHUNK_PREFILL_CONFIG=chunk_prefill_full.conf VLLM_PAGED_DECODE_CONFIG=paged_decode_full.conf pip install .
```

See [KERNEL_CONFIGURATION.md](KERNEL_CONFIGURATION.md) for detailed guidance on kernel configuration, presets, and troubleshooting missing kernels.

## Testing

Run the full test suite with pytest:

```bash
pytest tests/
```

Individual test modules cover activations, cache operations, attention, MoE, LoRA, quantization, and memory utilities. See the [`tests/`](tests/) directory for the complete list.

## Benchmarks

Benchmark scripts for individual kernels are in the [`benchmark/`](benchmark/) directory:

```bash
python benchmark/benchmark_layernorm.py
python benchmark/benchmark_lora.py
python benchmark/benchmark_grouped_topk.py
# etc.
```

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
