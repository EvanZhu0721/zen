# Third-party sources

The [upstream MIT license](LICENSE.llama.cpp) applies to all llama.cpp and GGML material, including excerpts and adaptations in this archive. Zen's own license does not change those terms.

## Upstream source edits

[ggml-org/llama.cpp, tag b13171](https://github.com/ggml-org/llama.cpp/tree/b13171) at revision `88405c1afe4557e6e90e078650d94d61a3a568aa` supplies llama.cpp and GGML. Its [upstream license and copyright notice](https://github.com/ggml-org/llama.cpp/blob/b13171/LICENSE) apply to upstream material, including context and adapted lines in [native/llama.patch](native/llama.patch).

| Source in b13171 | Use in Zen |
| --- | --- |
| `src/llama-context.cpp` | Context reuse, draft graph slots, scheduler entry points |
| `src/llama-graph.cpp` | Dense projection splits for prefill |
| `src/llama-mmap.cpp` | Register mapped GGUF shards for loading expert mirrors |
| `src/llama-memory-recurrent.cpp` | Recurrent state layout for four-row replay |
| `src/models/qwen4exp.cpp` | Trunk and MTP graphs, residency, prefetch, output projection |
| `ggml/src/ggml.c`, `ggml/src/ggml-backend.cpp` | [scheduler.py](scheduler.py) selects the functions used to form the local `schedule.cpp` before applying the scheduler portion of the diff |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` and `ggml-vulkan-types.h` | [Swell's local Vulkan patch](native/swell/vulkan.patch) adapts pipelines, dispatch and queue selection |
| `ggml/src/ggml-vulkan/vulkan-shaders/` | [Swell shaders](native/swell) include adapted matrix multiplication, routing, activation, normalization and recurrent kernels. The builder reads the original `mul_mmq_cm1.comp` and shared headers from b13171. |

[The Swell trunk patch](native/swell/swell.patch) includes further changes to the upstream units above. The llama.cpp MIT notice covers all copied and adapted GGML material in these patches and shader files.

The original source tree and the [matching Windows Vulkan release](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) are external build inputs. Preserve upstream notices when distributing derived sources or binaries.

## External tools and runtime inputs

- [MinGW-w64](https://www.mingw-w64.org/), [CMake](https://cmake.org/), [Ninja](https://ninja-build.org/) and Git build the DLL. The compiler links its own runtime statically.
- Swell additionally uses MSVC, Vulkan headers and loader import library, [Shaderc](https://github.com/google/shaderc) `glslc` and [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers) to build the GGML Vulkan plugin locally.
- [Node.js](https://nodejs.org/) runs [@webgpu/glslang 0.0.15](https://www.npmjs.com/package/@webgpu/glslang/v/0.0.15) to compile the GLSL compute shaders. [native/kernels.py](native/kernels.py) emits the other SPIR-V programs directly.
- [NumPy](https://numpy.org/), [PyOpenCL](https://github.com/inducer/pyopencl) and [Jinja](https://jinja.palletsprojects.com/) provide arrays, OpenCL bindings and sandboxed chat-template rendering. See [requirements.txt](requirements.txt).
- AMD's Vulkan and OpenCL drivers, the Vulkan loader and the runtime libraries from the matching GGML distribution must be installed or supplied locally.
- Qwen4-35B-A3B UD-Q6_K_XL GGUF shards, vocabulary and embedded template are user-supplied. Model and quantization terms remain with their respective providers.
- Historical evaluation used `@earendil-works/pi-coding-agent` 1.10.0. The standalone chat prototype has no Pi dependency.

No third-party package, model file, precompiled shader or executable is bundled here.
