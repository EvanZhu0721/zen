# Zen v0.1.1 · Pier

This patch fixes chat recovery on Windows. It uses the same native build and model files as [v0.1.0](https://github.com/EvanZhu0721/zen/releases/tag/v0.1.0).

- A message that exceeds the context window now leaves the previous turns intact. Shorten it and try again. One-shot prompts still exit with an error.
- Press Ctrl+C during generation to discard the current turn. Zen clears the interrupted cache, restores the sampling position and rebuilds the previous messages on the next request. Press Ctrl+C at the input prompt to exit.
- Raw token generation now skips incomplete copy matches on one- and two-token prompts.

All 34 CPU tests passed. Two additional interactive subprocess checks used real stdin, a process-local SIGINT and a scripted backend. The [GPU measurements and quality limits](https://github.com/EvanZhu0721/zen/blob/v0.1.0/RELEASE.md) belong to v0.1.0. The 4K scope is unchanged. Prefix reuse can exceed the 3% TV goal. Use `--no-prefix-cache` for fresh prompts.

[Build and run](https://github.com/EvanZhu0721/zen/blob/v0.1.1/README.md#build-on-windows-x64) · [Changes since v0.1.0](https://github.com/EvanZhu0721/zen/compare/v0.1.0...v0.1.1)

---

# Zen v0.1.0 · Pier

Pier is the first tagged Zen source release. It targets one Qwen4-35B-A3B UD-Q6_K_XL sequence on an RX 7900 XTX with 24 GB of VRAM under Windows x64.

## Run Pier

Follow the [Windows build instructions](https://github.com/EvanZhu0721/zen/blob/v0.1.0/README.md#build-on-windows-x64). Supply the two GGUF shards and the matching llama.cpp b13171 source and Vulkan runtime separately. Rebuild the trunk and Swell plugin together. The archive contains source and license notices only.

After building Swell, run this in the same PowerShell session for the 4K configuration with fresh prompts.

```powershell
& $py zen.py --profile swell --model $model --runtime $runtime --q6-decode --adaptive --no-prefix-cache --stats
```

Omit `--no-prefix-cache` to reuse previous turns. This reduces first-token latency and can change the reply. Cove remains the CLI default and uses the stock Vulkan plugin. Run `python zen.py --version` to check your checkout. The default reply limit is 1,024 tokens within the 4,096-token window.

## Changes

- Swell can match the order of Q6 expert calculations, projection precision and attention splits used during single-token decoding. At 4K, the Q6 path also clears discarded value rows after restoring a prefix.
- Adaptive verification uses draft confidence and the measured cost of checking two or four rows. Optional temperature sampling shares position-indexed noise between the draft and the full vocabulary verifier. Pass `-t 0.7 --seed 123` to try it.
- The 128K and 256K windows, eight-row verification and cross-layer expert prefetch are experimental. They are opt-in and have separate memory and performance characteristics.

## Release checks

Both profiles built from a clean checkout. All 30 CPU tests passed. Both terminal configurations recalled a six-digit code on a second turn. Two seeded Swell launches gave the same replies. The fresh-prompt check reused zero tokens.

| Local measurement | First run | Second run |
| --- | ---: | ---: |
| Warm Pi decode, tok/s | 197.86 | 199.44 |
| Mean time to first token, ms | 348.39 | 346.12 |
| Tool tasks passed | 12/12 | 12/12 |

These are two independent loads of Swell with `--q6-decode --adaptive` and prefix reuse. Each used the same 33 requests, with the three suites in opposite order. Decode divides tokens after each first token by total decode time. The Pi harness and its inputs are private. The two runs repeat the same tasks.

For a public input, the README prefill command on the first 2,560 tokens of b13171's `src/llama-context.cpp` gave warm medians of **4,400.3 tok/s** on Swell with the Pier flags and **1,460.5 tok/s** on default Cove. Each result covers seven warm passes in one load with prompt reuse disabled. This is a single file and GPU.

## Quality limits

In a separate replay with a smaller expert cache, we compared the first-token distribution for each of 33 fixed requests with a fresh llama.cpp b13171 evaluation of the same Q6 tokens. Mean total variation was **6.53% with prefix reuse** and **0.00002% with full prompt recomputation**. Mean first-token latency in this replay was 520 ms and 683 ms respectively. The 21 continuations alone averaged 10.27% TV with reuse.

Prefix reuse misses the 3% target on this comparison. Recomputing prompts changes the floating-point execution order. Neither measurement establishes agreement across all generated tokens or the 2% target against BF16. The release covers local 4K operation on the stated hardware. It carries no long-context quality guarantee.
