"""Build the Windows DLL without loading a model or initializing either GPU API."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scheduler import scheduler_base

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "native"
REV = "88405c1afe4557e6e90e078650d94d61a3a568aa"
DLLS = ("ggml.dll", "ggml-base.dll", "ggml-cpu-zen4.dll", "ggml-vulkan.dll", "libomp.dll")


def build_dir(profile):
    return ROOT / "build/swell" if profile == "swell" else ROOT / "build"


def prepare(src, gen, glslang, profile="cove"):
    from native.kernels import write_header

    gen.mkdir(parents=True, exist_ok=True)
    for name in ("llama-context.cpp", "llama-memory-recurrent.cpp", "llama-mmap.cpp",
                 "llama-graph.cpp", "models/qwen4exp.cpp"):
        unit = src / "src" / name
        (gen / unit.name).write_text(unit.read_text("utf8"), encoding="utf8", newline="\n")
    (gen / "schedule.cpp").write_text(scheduler_base(src / "ggml/src"), encoding="utf8", newline="\n")
    # Apply only to generated files, even inside a larger Git working tree.
    subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", NATIVE / "llama.patch"],
                   cwd=gen, env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(gen.parent)), check=True)
    write_header(gen / "kernels.inc")
    from native import expert
    expert.write_header(gen / "expert.inc")
    with (gen / "many.inc").open("wb") as out:
        subprocess.run(["node", NATIVE / "shaders.cjs", glslang, gen / "fjord.inc", profile],
                       stdout=out, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path, help="llama.cpp b13171 Git checkout")
    parser.add_argument("--runtime", required=True, type=Path, help="b13171 Windows Vulkan DLL directory")
    parser.add_argument("--profile", choices=("cove", "swell"), default="cove")
    parser.add_argument("--glslc", type=Path, default=shutil.which("glslc"), help="Swell Vulkan compiler")
    parser.add_argument("--glslang", type=Path, default=ROOT / "node_modules/@webgpu/glslang")
    parser.add_argument("-j", type=int, default=4, help="parallel compiler jobs")
    parser.add_argument("--prepare-only", action="store_true", help="stop before CMake")
    args = parser.parse_args()
    src, runtime = args.src.resolve(), args.runtime.resolve()
    for tool in ["git", "node"] + ([] if args.prepare_only else ["cmake", "ninja", "g++"]):
        if not shutil.which(tool):
            parser.error(f"missing {tool} on PATH")
    if subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip() != REV:
        parser.error(f"expected llama.cpp b13171 ({REV})")
    for file in [runtime / name for name in DLLS] + [args.glslang / "package.json"]:
        if not file.is_file():
            parser.error(f"missing {file}")
    build = build_dir(args.profile)
    swell = args.profile == "swell"
    if swell:
        from native.swell import build as vk
        if not args.glslc or not args.glslc.is_file():
            parser.error("Swell requires glslc on PATH or --glslc")
        if not args.prepare_only and not shutil.which("cl"):
            parser.error("Swell requires an x64 Visual Studio Native Tools prompt")
    prepare(src, build / "generated", args.glslang.resolve(), args.profile)
    if swell:
        vk.prepare(src, build, args.glslc.resolve())
    if args.prepare_only:
        return
    if sys.platform != "win32":
        parser.error("native build requires Windows x64")
    if swell:
        vk.build_plugin(build, runtime, args.glslc.resolve(), args.j)
    subprocess.run(["cmake", "-G", "Ninja", "-S", ROOT, "-B", build,
                    "-DCMAKE_CXX_COMPILER=g++", f"-DZEN_SWELL={'ON' if swell else 'OFF'}",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG",
                    f"-DLLAMA_SRC={src.as_posix()}", f"-DRUNTIME={runtime.as_posix()}"], check=True)
    subprocess.run(["cmake", "--build", build, "--parallel", str(args.j)], check=True)
    print(build / "trunk.dll")


if __name__ == "__main__":
    main()
