"""Local single-sequence chat for Zen on Windows x64."""
import argparse
import codecs
import ctypes as ct
import importlib.util
import math
import os
from pathlib import Path
import sys

from build import DLLS, ROOT, build_dir
from chain import WINDOW, LONG_WINDOW, FULL_WINDOW, generate
import weights


def check(runtime, model, profile="cove"):
    """Inspect files and Python package locations without loading a GPU driver."""
    problems = []
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        problems.append("Use 64-bit Windows and 64-bit Python")
    build = build_dir(profile)
    files = [build / "trunk.dll", ROOT / "native/head.cl", ROOT / "native/sample.cl", model, *(runtime / name for name in DLLS)]
    if profile == "swell":
        files.extend(build / "plugins" / name for name in ("ggml-cpu-zen4.dll", "ggml-vulkan.dll"))
    for file in files:
        if not file.is_file():
            problems.append(f"Missing {file}")
    for package in ("numpy", "pyopencl", "jinja2"):
        spec = importlib.util.find_spec(package)
        if spec is None:
            problems.append(f"Missing Python package {package}")
        elif package == "pyopencl":
            libs = Path(spec.origin).resolve().parents[1] / "pyopencl.libs"
            if len(list(libs.glob("opencl-*.dll"))) != 1:
                problems.append("Expected one OpenCL loader in pyopencl.libs (Windows wheel)")
    if problems:
        raise SystemExit("\n".join(problems))
    weights.validate(model)


def render_template(model):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    source = model.pi_template()
    if not source:
        raise ValueError("GGUF has no chat template")
    text = source.decode("utf8")
    for tag in ("generation", "endgeneration"):
        text = text.replace("{%- " + tag + " -%}", "")
    env = ImmutableSandboxedEnvironment()
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    return env.from_string(text)


class PromptTooLong(ValueError):
    """The rendered prompt leaves no room to generate a reply."""


def reply(b, template, messages, limit, stats):
    model = b.trunk
    prompt = template.render(messages=messages, tools=None, enable_thinking=False,
                             add_generation_prompt=True).encode()
    ids = (ct.c_int32 * b.window)()
    n = model.pi_encode(prompt, len(prompt), ids, b.window)
    if n < 0 or n >= b.window:
        raise PromptTooLong(f"Prompt uses {abs(n)} tokens. Shorten the message or start a new chat within {b.window} tokens.")
    if n == 0:
        raise ValueError("Empty tokenized prompt")
    history = []
    buf = ct.create_string_buffer(4096)
    decode = codecs.getincrementaldecoder("utf8")("replace").decode
    parts = []
    for token in generate(b, ids[:n], min(limit, b.window - n), history):
        size = model.pi_piece(token, buf, len(buf))
        if size == 0:
            break
        if size < 0:
            raise ValueError("Invalid token piece")
        parts.append(decode(buf.raw[:size]))
        print(parts[-1], end="", flush=True)
    parts.append(decode(b"", final=True))
    print(parts[-1], flush=True)
    reused = model.pi_finish(0)
    if stats:
        counts = [sum(d == depth for d, _ in history) for depth in (1, 3, 7)]
        switches = sum(prev[0] != cur[0] for prev, cur in zip(history, history[1:]))
        print(f"prompt={n} reused={reused} depth7={counts[2]} depth3={counts[1]} depth1={counts[0]} "
              f"switches={switches}", file=sys.stderr)
    return "".join(parts)


def prefill(b, text):
    """Measure forward and first-token latency separately with exact-prefix reuse disabled."""
    from statistics import median
    from time import perf_counter_ns

    length = 2560
    ids = (ct.c_int32 * max(len(text), length))()
    n = b.trunk.pi_encode(text, len(text), ids, len(ids))
    if n < length:
        raise ValueError(f"Expected at least {length} tokens, got {n}")
    prompt = ids[:length]
    forward, first = [], []
    for i in range(8):
        start = perf_counter_ns()
        hidden = b.forward(prompt, True)
        ready = perf_counter_ns()
        token = b.project(hidden, True)
        end = perf_counter_ns()
        if b.trunk.pi_finish(0):
            raise RuntimeError("Unexpected prefix reuse")
        ms, total = (ready - start) / 1e6, (end - start) / 1e6
        print(f"{'warm' if i else 'first'} forward_ms={ms:.2f} tok/s={1000*length/ms:.1f} "
              f"first_token_ms={total:.2f} token={token}")
        if i:
            forward.append(ms)
            first.append(total)
    print(f"warm median tokens={length} forward_ms={median(forward):.2f} "
          f"tok/s={1000*length/median(forward):.1f} first_token_ms={median(first):.2f}")


def context_size(value):
    sizes = {"4k": WINDOW, "128k": LONG_WINDOW, "256k": FULL_WINDOW}
    return sizes[value.lower()] if value.lower() in sizes else int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="Zen 0.1.1 (Pier)")
    parser.add_argument("--runtime", type=Path, required=True, help="b13171 Windows Vulkan DLL directory")
    parser.add_argument("--model", type=Path, required=True, help="first UD-Q6_K_XL GGUF shard")
    parser.add_argument("--profile", choices=("cove", "swell"), default="cove")
    parser.add_argument("--context", default=WINDOW, type=context_size,
                        choices=(WINDOW, LONG_WINDOW, 262144, FULL_WINDOW), metavar="SIZE",
                        help="4k (default), 128k, 256k (262144 input + 8192 reply), or exact capacity")
    parser.add_argument("--max-verify", type=int, default=4, choices=(4, 8),
                        help="maximum adaptive verification rows, 8 is experimental")
    parser.add_argument("--warm-verify", action="store_true",
                        help="prepare both 4/8 verification graphs after prefill (adds first-token work)")
    parser.add_argument("--no-prefix-cache", action="store_true",
                        help="recompute the full prompt on each turn, keeping the within-turn KV cache")
    parser.add_argument("--reserve-mib", type=int, help="leave extra VRAM headroom by caching fewer experts in Swell")
    parser.add_argument("--expert-prefetch", choices=("pages", "lend"),
                        help="experimental Swell prefill schedule for long prompts")
    parser.add_argument("--check", action="store_true", help="inspect prerequisites without starting inference")
    parser.add_argument("-t", "--temperature", type=float, default=0,
                        help="0 for greedy (default), positive for full-vocabulary sampling")
    parser.add_argument("--seed", type=int, help="unsigned 64-bit sampling seed")
    parser.add_argument("--adaptive", action="store_true",
                        help="choose two or four verification rows from draft confidence at 4K")
    parser.add_argument("--q6-decode", action="store_true",
                        help="use stock Q6 single-token arithmetic in speculative verification")
    parser.add_argument("--stats", action="store_true", help="print depth and reuse counters to stderr")
    parser.add_argument("-n", "--max-tokens", type=int, default=1024)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--prefill", type=Path, metavar="FILE", help="time the first 2560 tokens of UTF-8 text")
    inputs.add_argument("--prompt-file", type=Path, metavar="FILE", help="read one UTF-8 prompt from disk")
    inputs.add_argument("prompt", nargs="?", help="omit for interactive chat")
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("temperature must be finite and nonnegative")
    if args.seed is not None and not 0 <= args.seed < 2**64:
        parser.error("seed must fit in uint64")
    if not 1 <= args.max_tokens < args.context:
        parser.error(f"max-tokens must be between 1 and {args.context-1}")
    if args.warm_verify and args.no_prefix_cache:
        parser.error("--warm-verify requires the prefix cache")
    if args.warm_verify and (args.max_verify != 8 or args.prefill):
        parser.error("--warm-verify requires --max-verify 8 and generation")
    if args.expert_prefetch and args.profile != "swell":
        parser.error("--expert-prefetch requires --profile swell")
    if args.reserve_mib is not None:
        minimum = 3072 if args.context == WINDOW else 3264
        if args.profile != "swell" or not minimum <= args.reserve_mib <= 8192:
            parser.error(f"--reserve-mib requires Swell and a value from {minimum} to 8192 MiB")
        os.environ["ZEN_RESERVE_MIB"] = str(args.reserve_mib)
    if args.seed is not None:
        os.environ["ZEN_SEED"] = str(args.seed)
    os.environ["ZEN_TEMPERATURE"] = str(args.temperature)
    if args.adaptive:
        os.environ["ZEN_ADAPTIVE"] = "1"
    if args.q6_decode:
        os.environ["ZEN_Q6_DECODE"] = "1"
    if args.expert_prefetch:
        os.environ["ZEN_EXPERT_PREFETCH"] = args.expert_prefetch
    runtime, model = args.runtime.resolve(), args.model.resolve()
    check(runtime, model, args.profile)
    if args.check:
        print("File, package and tensor header checks passed. No hardware or inference test performed.")
        return
    if args.prompt_file:
        args.prompt = args.prompt_file.read_text(encoding="utf-8-sig")
    os.environ.update(Q6_LLAMA=str(runtime), Q6_GGUF=str(model), ZEN_PROFILE=args.profile,
                      ZEN_CONTEXT=str(args.context), ZEN_MAX_VERIFY=str(args.max_verify),
                      ZEN_WARM_VERIFY=str(int(args.warm_verify)),
                      ZEN_PREFILL_ONLY=str(int(bool(args.prefill))),
                      Q6_PI_CACHE="0" if args.prefill or args.no_prefix_cache else "1")
    import backend
    if args.stats and backend.sampler:
        print(f"temperature={args.temperature} seed={backend.sampler.seed}", file=sys.stderr)

    if args.prefill:
        # Use the same reset and tail handling as chain.generate.
        if args.profile == "swell" and not backend.trunk.set_width(4):
            raise RuntimeError("Swell verification width unavailable")
        prefill(backend, args.prefill.read_bytes())
        return
    chat = render_template(backend.trunk)
    if args.prompt is not None:
        if args.prompt:
            reply(backend, chat, [{"role": "user", "content": args.prompt}], args.max_tokens, args.stats)
        return
    messages = []
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            return
        if not text:
            return
        turn = {"role": "user", "content": text}
        position = backend.sampler.position if backend.sampler else 0
        try:
            answer = reply(backend, chat, messages + [turn], args.max_tokens, args.stats)
        except PromptTooLong as exc:
            print(exc, file=sys.stderr)
            continue
        except KeyboardInterrupt:
            backend.queue.finish()
            backend.trunk.pi_clear()
            if backend.sampler:
                backend.sampler.position = backend.sampler.draft_position = position
            print("\nTurn cancelled. Previous messages kept.", file=sys.stderr)
            continue
        messages.extend((turn, {"role": "assistant", "content": answer}))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
