# Zen v0.1.1 · Pier

Zen runs **Qwen4-35B-A3B UD-Q6_K_XL** on one **Radeon RX 7900 XTX** under Windows x64. It streams one conversation in a terminal. History and prefix checkpoints live in memory. There is no server, tool runner or saved chat history.

This [source release](RELEASE.md) supports a 4,096-token window, greedy generation and four-row verification. The default **Cove** profile uses the stock Vulkan plugin. [**Swell**](#build-swell) builds a custom plugin. Use `--profile swell --q6-decode --adaptive` for the Pier configuration tested on the target card. Temperature sampling is optional. Long windows, eight-row verification and expert prefetch remain experimental.

**Quality limit.** Reusing a prefix can change next-token probabilities. In a 33-request replay on v0.1.0, mean first-token TV against a fresh llama.cpp Q6 computation was 6.53%, above our 3% target. Add `--no-prefix-cache` to recompute each prompt at the cost of higher first-token latency. Agreement with BF16 at 2% TV remains unverified. See the [scope and measurements](RELEASE.md) before comparing speeds.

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

Keep models, private inputs and logs outside the checkout. Share only reviewed source files and both license notices. Generated DLLs, build logs and Vulkan layer manifests can contain absolute paths. Archiving the working directory also includes ignored files.

Run `python zen.py --version` to identify this checkout without loading the model. The examples use the Windows Python launcher (`py`). If it is unavailable, use `python -m venv .venv` with 64-bit CPython 3.13 on PATH. For UTF-8 when redirecting output, use `& $py -X utf8 zen.py ...`.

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

[build.py](build.py) reads the external checkout, materializes six translation units in `build/generated`, applies [one consolidated diff](native/llama.patch) there, and compiles the compute shaders. [CMake](CMakeLists.txt) links the replacement units and the remaining upstream sources into `build/trunk.dll`. Cove requires neither a prebuilt trunk nor a Vulkan SDK. Use `--prepare-only` to inspect the generated sources, `--glslang` to point to an existing package directory or `-j 2` to reduce build memory. Use a fresh build directory when changing the compiler or dependency paths.

`--check` inspects files, package locations, the loader path and GGUF headers. It cannot establish driver compatibility, available VRAM, model integrity or numerical correctness.

## Build Swell

Use the same inputs and Python environment as above. Run the commands in an x64 Visual Studio Developer PowerShell with MSVC, MinGW `g++` and Ninja on PATH. Add a recent Vulkan SDK with cooperative matrix support, `glslc` and the SPIRV-Headers CMake package. The build check used MSVC 19.44, Vulkan headers 1.4.372 and a locally built Shaderc compiler. If installed separately, add the SPIRV-Headers installation prefix to `CMAKE_PREFIX_PATH`. Use `--glslc PATH` to select a specific compiler. In a new shell, return to the Zen directory and adjust the three paths below.

```powershell
$py = ".\.venv\Scripts\python.exe"
$runtime = "..\runtime-b13171"
$model = "..\models\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
& $py build.py --profile swell --src ..\llama-b13171 --runtime $runtime
& $py zen.py --profile swell --runtime $runtime --model $model --check
& $py zen.py --profile swell --runtime $runtime --model $model --stats
```

[The Swell builder](native/swell/build.py) applies [the trunk changes](native/swell/swell.patch) to generated Cove sources and [the Vulkan changes](native/swell/vulkan.patch) to a local copy of GGML. MSVC builds the plugin and MinGW builds the trunk. Both live under `build/swell`. The supplied checkout, runtime DLLs and default Cove build stay in place. The first build compiles the GGML shader library as well as the Zen kernels.

## Run

```powershell
& $py zen.py --runtime $runtime --model $model --stats -n 128 "Explain why an eclipse occurs."
& $py zen.py --runtime $runtime --model $model --stats
& $py zen.py --profile swell --runtime $runtime --model $model --context 128k --stats -n 8200
& $py zen.py --profile swell --runtime $runtime --model $model --context 256k --prompt-file ..\llama-b13171\src\llama-context.cpp
& $py zen.py --profile swell --runtime $runtime --model $model -t 0.7 --seed 12 --stats
& $py zen.py --profile swell --runtime $runtime --model $model --max-verify 8 --warm-verify --stats
& $py zen.py --profile swell --runtime $runtime --model $model --q6-decode --adaptive --stats
```

The 256k example uses an existing source file to exercise file input. Supply your own UTF-8 text to test a full window. Omit the prompt for an interactive conversation. An oversized message leaves earlier turns intact. Press Ctrl+C during generation to discard the unfinished turn. The next reply rebuilds the last completed history. An empty line or Ctrl+C at the input prompt exits. Each process owns one sequence. The window includes the rendered chat history and reply. The default reply limit is 1,024 tokens. Restart to clear history. Output streams as UTF-8. The stats line reports prompt length, reused prefix length, counts of rounds at each depth and width switches.

Rebuild the selected profile before trying a new window. `--context 128k` allocates 131,072 total positions. `--context 256k` allocates 270,336 so a rendered prompt of 262,144 tokens leaves 8,192 for the reply. Numeric `262144` selects that exact total including the reply. The output limit still applies. Long mode advances the trunk and draft together in 512-token blocks. It leaves a 3,264 MiB memory reserve for the desktop and growing workspaces. The extra KV memory reduces the number of resident experts. Prompts longer than 8,192 tokens skip the backup snapshot, so editing history can require reading the prompt again. The 4K measurements below apply to the default window.

`--q6-decode` opts into Pier's Q6 verification arithmetic. The first 14 expert layers pack activations in Q8_K blocks and follow the stock CPU reduction and SwiGLU order on the GPU. Selected Q8_0 projections keep the activation precision of a single-token call. In Swell's 4K window the verifier also partitions attention like a single query, even when it checks four or eight rows. The prompt tail uses the original partitions. Rebuild both the plugin and the trunk for this change. The weight files stay unchanged. Compare against a running Q6 sequence using the same prompt and token history. Recomputing the entire prefix can produce a different distribution even in stock llama.cpp. Cove uses the original Vulkan plugin and retains its partition boundaries.

When this option is active, the 4K path clears unused value rows after it restores a prefix. On the tested RX 7900 XTX, values beyond the current sequence could change the next distribution after a branch was discarded. This check covers contiguous FP16 value storage on the target model. Long contexts use a separate cache path.

Temperature defaults to zero. A positive `-t` samples from the complete vocabulary with position-indexed Gumbel noise and uses about 485 MiB of additional output-head storage. To repeat the noise sequence on the same build, pass the same unsigned 64-bit `--seed`. Without a seed the process draws one and reports it under `--stats`. Different histories or launch configurations can change the logits.

`--reserve-mib 6912` asks Swell to leave more memory free when sizing the expert cache. The default is 3,072 MiB at 4K and 3,264 MiB in long mode. You can raise it to 8,192 MiB. Smaller caches can reduce Windows commit pressure and slow down inference. This is a sizing target at startup, not a hard limit on memory usage.

`--no-prefix-cache` reads the entire chat history again on each turn. Use it to compare a fresh prompt against a reused prefix. It keeps the within-turn KV cache and the expert cache. It cannot be combined with `--warm-verify`, which needs a saved prompt.

`--adaptive` lets 4K generation decide after each model draft whether to verify two or four rows. It uses the concentration of the draft shortlist, the remaining output budget and measured verification costs. With positive temperature the signal includes the same position-specific noise used for the draft. The shortlist signal never selects an output token. The verifier makes that decision. The default costs in `policy.DraftBudget` were measured with Swell and `--q6-decode` on one RX 7900 XTX. Long contexts keep the history policy.

`--max-verify 8` enables experimental seven-token drafts in the 4K window. It requires recent successful rounds and an unambiguous continuation from the confirmed prefix. The verifier still checks every token. The engine falls back to four rows if the cache cannot support eight. Optional `--warm-verify` spends extra time after prefill preparing the four- and eight-row graphs, plus the two-row graph with `--adaptive`. The 1–32 sweep remains a separate lab experiment.

Keep the GPU free and use one process at a time. Zen creates a Vulkan layer manifest under the selected build directory and enables it during initialization. The 4K Windows memory reserve target is 1,140 MiB for Cove and 3,072 MiB for Swell. The larger Swell margin reduced paging on a busy 24 GB desktop in repeated short and long prompt sequences. It leaves fewer local expert slots. Both long-window profiles reserve 3,264 MiB. If a background launcher lowered I/O priority, Swell tries to restore normal priority for its own process. The lab's external residency monitor, retry loop, CPU pinning and device lock are absent. A busy desktop, a different driver or another GPU at index zero can cause allocation failures, paging or incorrect device selection. This is a hardware-specific research build.

## Read the algorithm

1. [proposals.py](proposals.py) searches confirmed context for repeated token spans and structured continuations such as JSON fields, XML delimiters and Markdown rows. It can supply an entire proposal or complete an MTP draft. [chain.py](chain.py) asks the model to draft any remaining positions.
2. [policy.py](policy.py) waits for eight consecutive rounds at the same depth before switching. At depth three it counts hits beyond the first in each round and drops to one if their sum is below two. At depth one it returns to three after at least six hits. This limits expensive graph changes. The context edge can force a pair.
3. [trunk.cpp](native/trunk.cpp) verifies the last committed token and the drafts together in two or four rows, or eight with the experimental option. A mismatch emits the verifier's correction and rolls back later rows. Full acceptance yields one extra prediction. The next MTP call repairs deferred state using verified tokens.
4. [cache.hpp](native/cache.hpp) manages 31 partial expert banks alongside nine fully resident layers. [prior.hpp](native/prior.hpp) and [cuts.hpp](native/cuts.hpp) contain the frozen expert ordering and eight-slot eviction order derived from aggregate development frequencies. The loader allocates in batches and rechecks the Windows memory budget before adjusting slot counts. Prefill borrows bank storage and restores it while [the final four rows](native/fjord.hpp) run. These rows use Q8_K activation packing on the GPU for the first 14 expert layers.
5. [replay.hpp](native/replay.hpp) and [layer.hpp](native/layer.hpp) reuse recorded Vulkan work when graph and storage checks allow it. [backend.py](backend.py) submits OpenCL work for the [output head](native/head.cl). The head screens candidates before refinement. Draft experts are repacked from Q8_0 to Q4_0 at load time. Verification uses Zen's own trunk and head, so tokens can differ from stock inference.

### Swell prefill path

Swell batches up to five 512-token pages while preserving page visibility and the final four-row checkpoint. It transfers the trunk state to the draft model on the GPU. [Resident Q6_K experts](native/swell/resident.comp) read their physical slots directly. For other experts, a separate transfer queue stages the three projections. [A compute pass](native/swell/transfer.comp) restores replaced slots after their last read. The first layer overlaps embedding reads for prompts of at least 512 tokens.

### Optional cross-layer prefetch

The fully resident Q6_K layers now use Swell's coalesced matrix stores on compatible prefill pipelines. The original pipeline remains available if compilation or layout matching fails. Expert selection and decode are unchanged.

Set `$inputFile` to a UTF-8 document with at least 2,560 tokens. For long prompts on this 7900 XTX, try one of the two extra transfer schedules with the same model and runtime. Leave the option out for the original layer pipeline.

```powershell
& $py zen.py --profile swell --runtime $runtime --model $model --expert-prefetch pages --prefill $inputFile
& $py zen.py --profile swell --runtime $runtime --model $model --expert-prefetch lend --prefill $inputFile
```

[The planner](native/swell/prefetch.hpp) runs only on wide passes of at least 2,048 rows. A 2,560-token prompt has a 2,556-row pass and a four-token tail. `pages` schedules each cold expert after the preceding consumer of that entry. `lend` also borrows up to 208 slots in later banks and restores them before their first read. It can add up to 511.875 MiB of host traffic for a pass without buying extra device pages. Both modes use the actual slot map. The transfer limits were calibrated for this model and GPU. The environment variable `ZEN_EXPERT_PREFETCH` accepts the same values before backend initialization.

At 2,816 fixed expert slots, 16 documents, 2,560 tokens and two timed passes in opposite order, the original pipeline, `pages` and `lend` reached 3,822, 3,987 and 4,033 tok/s with the original full-bank kernel. Combining `lend` with the new full-bank kernel reached 4,057 tok/s in that run. The gain from transfers alone fell to 3.46% at 3,248 slots. A separate build comparison on 16 documents with 128 generated tokens averaged 681.88 → 640.55 ms to the first token and 134.34 → 134.60 tok/s afterwards. The paired 95% interval for the decode change spans −0.16% to +0.59%. A timing regression smaller than this experiment can detect is possible.

Fresh prompts of 2,053 to 2,060 tokens use a single 1,536-row pass in place of two passes of 1,024 and 512 rows. The tiny remainder, final page and checkpoint stay on their original paths. On 16 documents in that range, mean warm first-token time fell from 1,550 to 1,203 ms with the kernel and transfer schedule held fixed. No other input length in the 4K window changes its split.

Compared with the original Swell, the final build returned bit-identical full-vocabulary scores at 345 positions across 69 input fixtures and 2,048 positions across 16 longer continuations. A separate 16-dialogue replay preserved all 2,304 generated tokens and the prefix lengths reused for follow-ups and rewritten tool replies. This tests changes relative to Swell at the same Q6 precision. The 4K window and existing limitations against higher precision references remain.

### Snapshot provenance

By default, Swell and Cove share the B/6125 depth policy with a maximum of three drafts. Pier adds optional adaptive stopping and seven-token drafts. The CLI replaces the Pi harness. It omits forced replay, route capture and scoring services. Earlier snapshots preserve [Cove](https://github.com/EvanZhu0721/zen/tree/ecebfbe) and [Cascade](https://github.com/EvanZhu0721/zen/tree/78bea83). Weights, calibration samples, request traces and benchmark sessions remain outside this tree.

## Historical measurements

The following results describe earlier builds. For measurements on Pier, see the [release notes](RELEASE.md).

### Swell prefill

Use a UTF-8 file that tokenizes to at least 2,560 tokens. Run each profile separately.

```powershell
$inputFile = "..\llama-b13171\src\llama-context.cpp"
& $py zen.py --profile swell --runtime $runtime --model $model --q6-decode --adaptive --prefill $inputFile
& $py zen.py --profile cove --runtime $runtime --model $model --prefill $inputFile
```

The CLI takes the first 2,560 raw tokens without a chat template. For Pier, use the flags shown above. Omit `--q6-decode --adaptive` when testing the earlier Swell build. Swell now uses the same verification width of four as interactive generation. Each pass recomputes the entire prefix, retaining the process and expert cache. The first pass is shown separately from the next seven. Throughput is 2,560 divided by forward time. First-token time also includes the output head and token retrieval. Neither interval includes loading or tokenization.

The standalone command at 93a4995 used the native default verification width of two. On 16 documents with the interactive cache disabled and 3,248 slots fixed, changing only that setting to four moved the original from 3,813 to 4,139 tok/s. First-position scores were identical but cache owners changed. Exclude that difference from optimization claims. At width four the combined build with `lend` reached 4,350 tok/s with matching scores and slot maps in this single-order comparison.

On the original standalone Swell snapshot (93a4995), the command above gave 3,641 tok/s on the first pass and a warm median of **4,166 tok/s** (614.45 ms forward, 615.11 ms to the first token). All eight passes returned token 10930. This is one file on one RX 7900 XTX.

The following lab measurements used one RX 7900 XTX, the same UD-Q6_K_XL shards, FP16 KV and a 4K window. The file cache was left intact. First passes include a fixed input tested at shorter lengths earlier in the process.

| Swell, 2,560 input tokens | Requests | Median forward rate | Forward time ≤640 ms |
| --- | ---: | ---: | ---: |
| First passes | 65 | 3,945 tok/s | 27/65 |
| Warm passes across six groups | 183 | 4,219 tok/s | 183/183 |

On eight documents with 128 generated tokens each, three runs per profile yielded **1,507 → 638 ms** median time to first token and **2,241 → 1,416 ms** mean end-to-end time from Cove to Swell. Decode moved from 166.1 to 163.7 tok/s. These runs used a 1,590 MiB reserve for both profiles and separate launches. The CLI defaults and available expert slots can differ.

The standalone Swell build reproduced all 248,320 next-token probabilities at each of 69 reference positions from the internal Swell build. Both use Zen's approximations. Against stock Q6, mean TV was 2.908% on 12 development prefixes. Two BF16 references gave 12.86% and 12.25% mean TV on that set, above the 2% goal. Those tests used only the 4K window.

### Cove on Pi

These are **private Pi harness results**, collected on one RX 7900 XTX with the same Q6 weights. Each load ran two rounds of three suites, with eleven requests and four tasks per suite. The second load repeated the same workloads. TTFT is the mean time to first token. Decode rate divides total tokens after each request's first by total decode time.

| Cove load | Requests | Tasks passed | Mean TTFT | Decode |
| --- | ---: | ---: | ---: | ---: |
| 1 | 66 | 24/24 | 302.39 ms | 250.00 tokens/s |
| 2 | 66 | 24/24 | 310.29 ms | 228.41 tokens/s |
| Pooled | 132 | 48/48 | 306.34 ms | 238.72 tokens/s |

These measurements show run-to-run variation. The old Cascade leaderboard used a different protocol. The CLI has no Pi dependency and does not reproduce the benchmark.

For a separate quality check, we compared full next-token distributions against llama.cpp b13171 serving the same GGUF. Mean total variation (TV) was **2.908%** over 12 complete prefixes. When the last token was supplied separately after caching the rest of each prefix, mean TV was **4.592%** with a maximum of **22.621%**. That exceeds the project's 3% target. The comparison does not establish BF16 parity, a general quality bound or performance at longer contexts.

Packaging checks covered a clean DLL build, agreement with the staged upstream units and shaders, and CPU tests. On the target GPU, the standalone backend reproduced the internal Cove distributions for both sets of 12 prefixes and reused prefix state in a two-turn chat.
