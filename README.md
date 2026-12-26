# Zen · Cascade

Zen is a single-sequence inference experiment for **Qwen4-35B-A3B UD-Q6_K_XL on a Radeon RX 7900 XTX**. This snapshot pairs the B/3316 backend with the Cascade profile and the B/6125 depth policy. B/6125 led the project's combined Pi leaderboard at **223.19 decoded tokens/s** under the historical protocol [below](#historical-results).

The public prototype runs local terminal chat. It has no network listener or agent tools. It keeps history and prefix checkpoints in process memory and does not save chat sessions to disk. Use the small CPU example to inspect the actual decision rule before building anything.

## License

Original Zen work uses [MIT + NO CLAUDE 1.0](LICENSE). The [llama.cpp MIT license](LICENSE.llama.cpp) remains in force for upstream material. See [third-party sources](THIRD_PARTY.md).

## Try the depth controller

Python 3.10+ and the standard library are enough for both commands.

```sh
python policy.py
python test_zen.py
```

The demo supplies synthetic hit counts to [the same function used during generation](policy.py). It starts at three draft tokens. Eight rounds with only one hit each cause a drop to one draft. Six hits in the next eight rounds bring depth three back. The change takes effect on the following round.

The tests enumerate every eight-round hit pattern at each depth and run the host loop against scripted verifier rows. They also check a rejected prompt copy, end-of-generation handling, context limits, split UTF-8 output, expert placement, SPIR-V instruction lengths and synthetic split GGUF headers. Neither command imports PyOpenCL or opens a model.

## Build on Windows x64

Use a short working path and a clean Git checkout. The commands below run from this repository in PowerShell. Supply the runtime and model separately. [Third-party sources and version notes](THIRD_PARTY.md) list what the build consumes.

Keep models, private inputs and logs outside the checkout. Share only reviewed source files and both license notices. Generated DLLs, build logs and `build/layer/replay.json` can contain absolute paths. Archiving the working directory also includes ignored files.

The examples use the Windows Python launcher (`py`). If it is unavailable, use `python -m venv .venv` with 64-bit CPython 3.13 on PATH. For UTF-8 when redirecting output, use `& $py -X utf8 zen.py ...`.

| Component | Required setup |
| --- | --- |
| GPU | RX 7900 XTX, 24 GB. The AMD driver must expose the card as GGML `Vulkan0` and OpenCL `gfx1100` with the AMD board-name extension. |
| CPU and RAM | Target a Zen 4 class x64 CPU with AVX2. The trunk uses 12 threads. Allow substantial system RAM for mapped weights and host buffers. The 31 expert mirrors alone span about 19 GiB. |
| Toolchain | Git, MinGW-w64 `g++` with C++17, CMake 3.20+, Ninja, Node.js and npm on PATH. The build check used GCC 16.1, CMake 4.3 and Node 24. |
| Python | Use 64-bit CPython 3.13 and the Windows wheels in [requirements.txt](requirements.txt). The native queue submission path expects the PyOpenCL wheel's bundled OpenCL loader. |
| llama.cpp | Clean **b13171** Git source plus the matching Windows x64 Vulkan runtime. The custom scheduler relies on this revision's private GGML layouts. |
| Model | The original two-shard Qwen4-35B-A3B UD-Q6_K_XL GGUF with MTP, embedded chat template, Q8_0 output head and matching expert layout. Keep both shards together and pass the first. |

```powershell
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git ..\llama-b13171
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
npm install --prefix . --ignore-scripts --no-save --no-package-lock "@webgpu/glslang@0.0.15"

$runtime = "..\runtime-b13171"
$model = "..\models\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
& $py build.py --src ..\llama-b13171 --runtime $runtime
& $py zen.py --runtime $runtime --model $model --check
```

Set `$runtime` to the directory containing `ggml.dll`, `ggml-base.dll`, `ggml-cpu-zen4.dll`, `ggml-vulkan.dll` and `libomp.dll`. Keep the rest of that release's CPU variants and companion DLLs together. Set `$model` to your first shard. Use trusted local files.

[build.py](build.py) reads the external checkout, materializes four translation units in `build/generated`, applies [one consolidated diff](native/llama.patch) there, and compiles the compute shaders. [CMake](CMakeLists.txt) links the replacement units and the remaining upstream sources into `build/trunk.dll`. No prebuilt trunk or Vulkan SDK is needed. Use `--prepare-only` to inspect the generated sources, `--glslang` to point to an existing package directory or `-j 2` to reduce build memory. Use a fresh build directory when changing the compiler or dependency paths.

`--check` inspects files, package locations, the loader path and GGUF headers. It cannot establish driver compatibility, available VRAM, model integrity or numerical correctness.

## Run

```powershell
& $py zen.py --runtime $runtime --model $model --stats -n 128 "Explain why an eclipse occurs."
& $py zen.py --runtime $runtime --model $model --stats
```

Omit the prompt for an interactive conversation. Submit an empty line to exit. Each process owns one sequence. The **4,096-token window** includes the rendered chat history and reply. The default reply limit is 1,024 tokens. Restart to clear history. Output streams as UTF-8. The stats line reports prompt length, reused prefix length, counts of rounds at each depth and width switches.

Keep the GPU free and use one process at a time. The prototype creates a Vulkan layer manifest under `build/layer` and enables it in the process during initialization. It uses the initial Windows reserve of 2,240 MiB. The lab's external residency monitor, retry loop, CPU pinning and device lock are absent. A busy desktop, a different driver or another GPU at index zero can cause allocation failures, paging or incorrect device selection. This is a hardware-specific research build.

## Read the algorithm

1. [proposals.py](proposals.py) searches confirmed context for repeated token spans and structured continuations such as JSON fields, XML delimiters and Markdown rows. It can supply an entire proposal or complete an MTP draft. [chain.py](chain.py) asks the model to draft any remaining positions.
2. [policy.py](policy.py) waits for eight consecutive rounds at the same depth before switching. At depth three it counts hits beyond the first in each round and drops to one if their sum is below two. At depth one it returns to three after at least six hits. This limits expensive graph changes. The context edge can force a pair.
3. [trunk.cpp](native/trunk.cpp) verifies the last committed token and the drafts together in two or four rows. A mismatch emits the verifier's correction and rolls back later rows. Full acceptance yields one extra prediction. The next MTP call repairs deferred state using verified tokens.
4. [cache.hpp](native/cache.hpp) manages 31 partial expert banks alongside nine fully resident layers. [prior.hpp](native/prior.hpp) and [cuts.hpp](native/cuts.hpp) contain the frozen expert ordering and eight-slot eviction order derived from aggregate development frequencies. The initial 181 cuts cap the layout at 6,560 slots. Available memory can reduce it further. Prefill borrows bank storage and can restore it asynchronously while the final four rows run.
5. [replay.hpp](native/replay.hpp) and [layer.hpp](native/layer.hpp) reuse recorded Vulkan work when graph and storage checks allow it. [backend.py](backend.py) submits OpenCL work for the [output head](native/head.cl). The head screens candidates before refinement. Draft experts are repacked from Q8_0 to Q4_0 at load time. Verification uses Zen's own trunk and head, so tokens can differ from stock inference.

### Snapshot provenance

The original launcher staged B/3316, enabled parallel routing, four-row verification and MTP, then applied the ordered Cascade transformations. This tree freezes their result with the B/6125 policy, depth cap three, prefix reuse enabled and the Windows memory reserve. The public CLI replaces the original Pi harness. It omits forced replay, route capture, scoring services and alternate profiles. The build reconstructs only the source units that depend on upstream code. The weights, calibration samples, request traces and benchmark sessions remain outside the tree.

## Historical results

The project's `pi-resident-v1` combined board used two loads with reversed order and warmup. Each suite had four tasks and eleven requests per pass. For each pass, sum completion tokens after the first token of each request, then divide by total decode seconds. These are aggregate counts and times for the dynamic arm.

| Suite | Timed tokens per pass | Pass 1 ms | Pass 2 ms | Lower tokens/s |
| --- | ---: | ---: | ---: | ---: |
| v1 | 619 | 2,887.65 | 2,867.74 | 214.36 |
| v2 | 445 | 1,962.12 | 1,945.89 | 226.80 |
| v3 | 460 | 2,011.48 | 1,988.72 | 228.69 |

The geometric mean of the three unrounded lower rates is **223.19 tokens/s**. The earlier `pi-live-v2` v3 score of 214.06 tokens/s belongs to a separate run. These measurements exclude prefill and first-token latency. They do not isolate the effect of adaptive depth. Run order and reuse matter.

Against the Q6 development reference, mean total variation across 12 full-vocabulary distributions was **2.908%** with a maximum of 8.513%. The mean passed the 3% gate. A separate final-token append diagnostic **failed** at **4.592%** mean and 22.621% maximum. This experiment establishes no BF16 equivalence, general quality bound or long-context result.

The packaging check built and linked the DLL from an empty build directory, compared generated upstream units and shader output with the staged sources, and ran CPU-only tests. **No model was loaded or GPU inference run during packaging.** The historical agent evaluation requires private inputs and infrastructure. The terminal prototype does not reproduce that evaluation or guarantee its throughput.
