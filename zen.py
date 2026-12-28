"""Local single-sequence chat for Zen on Windows x64."""
import argparse
import codecs
import ctypes as ct
import importlib.util
import os
from pathlib import Path
import sys

from build import DLLS, ROOT, build_dir
from chain import WINDOW, generate
import weights


def check(runtime, model, profile="cove"):
    """Inspect files and Python package locations without loading a GPU driver."""
    problems = []
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        problems.append("Use 64-bit Windows and 64-bit Python")
    build = build_dir(profile)
    files = [build / "trunk.dll", ROOT / "native/head.cl", model, *(runtime / name for name in DLLS)]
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


def reply(b, template, messages, limit, stats):
    model = b.trunk
    prompt = template.render(messages=messages, tools=None, enable_thinking=False,
                             add_generation_prompt=True).encode()
    ids = (ct.c_int32 * WINDOW)()
    n = model.pi_encode(prompt, len(prompt), ids, WINDOW)
    if not 0 < n < WINDOW:
        raise ValueError(f"Prompt uses {abs(n)} tokens. Start a new chat within {WINDOW} tokens.")
    history = []
    buf = ct.create_string_buffer(4096)
    decode = codecs.getincrementaldecoder("utf8")("replace").decode
    parts = []
    for token in generate(b, ids[:n], min(limit, WINDOW - n), history):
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
        deep = sum(d == 3 for d, _ in history)
        switches = sum(prev[0] != cur[0] for prev, cur in zip(history, history[1:]))
        print(f"prompt={n} reused={reused} depth3={deep} depth1={len(history)-deep} "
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="b13171 Windows Vulkan DLL directory")
    parser.add_argument("--model", type=Path, required=True, help="first UD-Q6_K_XL GGUF shard")
    parser.add_argument("--profile", choices=("cove", "swell"), default="cove")
    parser.add_argument("--check", action="store_true", help="inspect prerequisites without starting inference")
    parser.add_argument("--stats", action="store_true", help="print depth and reuse counters to stderr")
    parser.add_argument("-n", "--max-tokens", type=int, default=1024)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--prefill", type=Path, metavar="FILE", help="time the first 2560 tokens of UTF-8 text")
    inputs.add_argument("prompt", nargs="?", help="omit for interactive chat")
    args = parser.parse_args()
    if not 1 <= args.max_tokens < WINDOW:
        parser.error(f"max-tokens must be between 1 and {WINDOW-1}")
    runtime, model = args.runtime.resolve(), args.model.resolve()
    check(runtime, model, args.profile)
    if args.check:
        print("File, package and tensor header checks passed. No hardware or inference test performed.")
        return
    os.environ.update(Q6_LLAMA=str(runtime), Q6_GGUF=str(model), ZEN_PROFILE=args.profile,
                      Q6_PI_CACHE="0" if args.prefill else "1")
    import backend

    if args.prefill:
        prefill(backend, args.prefill.read_bytes())
        return
    chat = render_template(backend.trunk)
    messages = []
    while True:
        try:
            text = args.prompt if args.prompt is not None else input("> ")
        except EOFError:
            return
        if not text:
            return
        messages.append({"role": "user", "content": text})
        answer = reply(backend, chat, messages, args.max_tokens, args.stats)
        if args.prompt is not None:
            return
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
