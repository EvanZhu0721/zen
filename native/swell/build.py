"""Assemble the optional Swell profile from Cove and the b13171 GGML sources."""
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

HERE = Path(__file__).resolve().parent
ACC = "FLOAT16=1 COOPMAT=1 ACC_TYPE=float ACC_TYPEV2=vec2 ACC_TYPE_VEC4=vec4"
HALF = "FLOAT_TYPE=float16_t FLOAT_TYPEV2=f16vec2 FLOAT_TYPEV4=f16vec4"
OUT = "D_TYPE=float D_TYPE_VEC4=vec4"
Q8 = f"{ACC} {HALF} FLOAT_TYPEV8=f16mat2x4 DATA_A_Q8_0=1 {OUT}"
Q6 = f"MUL_MAT_ID=1 MUL_MAT_ID_USE_SUBGROUPS=1 DATA_A_Q6_K=1 {ACC} {OUT} {HALF}"


def _apply(directory, patch):
    subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", HERE / patch],
                   cwd=directory, check=True,
                   env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(directory.parent)))


def _compile(glslc, shaders, source, defines="", optimize=False):
    flags = ["-O"] if optimize else []
    flags.extend("-D" + item for item in defines.split())
    data = subprocess.check_output(
        [glslc, "-fshader-stage=compute", "--target-env=vulkan1.2",
         "-I", shaders, *flags, "-", "-o", "-"], input=source.read_bytes())
    return struct.unpack(f"<{len(data)//4}I", data)


def _compact(words, offset, pair):
    """Redirect only project(false, side*256+id, ...) in Cove's compiled Fjord."""
    w = list(map(int, words.split(",")))
    ops = []
    i = 5
    while i < len(w):
        n = w[i] >> 16
        if not n or i+n > len(w):
            raise ValueError("invalid Fjord module")
        ops.append((i, w[i] & 65535, w[i+1:i+n]))
        i += n
    # Reuse the dominating pointer type, buffer and route index of io[route].
    (io,) = [p[0] for _, op, p in ops if op == 71 and p[1:] == [33, 3]]
    main = next(i for i, op, _ in ops if op == 54)
    end = next(i for i, op, _ in ops if op == 56)
    body = [(i, op, p) for i, op, p in ops if main < i < end]
    j = next(j for j, (_, op, p) in enumerate(body) if op == 65 and p[2] == io)
    ptr, addr, _, zero, route = body[j][2]
    (_, load, (u, value, src)), (_, store, (var, val)) = body[j+1:j+3]
    check, slot, cold = [(i, p[1]) for i, op, p in body if op == 61 and p[2] == var]
    constants = {p[2]: p[1] for _, op, p in ops if op == 43 and p[0] == u}
    # The three loads of id feed id<256, meta[65+id], then the cold call.
    if (load, src, store, val) != (61, addr, 62, value) or not (
            w[check[0]+7:check[0]+9] == [check[1], constants[256]] and
            w[slot[0]+7:slot[0]+9] == [constants[65], slot[1]]):
        raise ValueError("unexpected Fjord route lookup")
    at, result = cold
    if pair:
        # The bounds check still uses 256. Only the cold side pitch changes.
        if w[at-5] != (5 << 16 | 132) or w[at-1] != constants[256]:
            raise ValueError("unexpected Fjord cold pitch")
        w[at-1] = constants[32]
    # OpIAdd, OpAccessChain, OpLoad. Keep the original load result ID and
    # every arithmetic function, including all NoContraction decorations.
    base = w[3]
    w[3] += 3
    w[at:at+4] = [5 << 16 | 128, u, base+1, base, route,
                  6 << 16 | 65, ptr, base+2, io, zero, base+1,
                  4 << 16 | 61, u, result, base+2]
    w[main:main] = [4 << 16 | 43, u, base, offset]
    return ",".join(map(str, w))


def _split(words):
    """Reproduce GGML's four possible FP16 control prefixes, sharing the body."""
    pos = 5

    def take(*ops):
        nonlocal pos
        start = pos
        while words[pos] & 65535 in ops:
            pos += words[pos] >> 16
        return words[start:pos]

    caps = words[:5] + take(17)
    extensions = take(10)
    imports = take(11, 14)
    entry = take(15)
    modes = take(16, 331)
    ext = (7 << 16 | 10, *struct.unpack("<6I", b"SPV_KHR_float_controls\0\0"))
    headers = []
    for flags in range(4):
        extra, controls = (), ()
        for bit, cap, mode in ((1, 4464, 4459), (2, 4467, 4462)):
            if flags & bit:
                extra += (2 << 16 | 17, cap)
                controls += (4 << 16 | 16, entry[2], mode, 16)
        headers.append(caps + extra + extensions + (ext if flags else ()) +
                       imports + entry + modes + controls)
    return headers, words[pos:]

def _array(words):
    lines = [",".join(map(str, words[i:i+16])) for i in range(0, len(words), 16)]
    return "{\n" + ",\n".join(lines) + "\n}"


def _resident(glslc, shaders):
    # Match GGML's unoptimized CM1 module compiled with the same glslc.
    src, original = _split(_compile(glslc, shaders, shaders / "mul_mmq_cm1.comp", Q6))
    dst, direct = _split(_compile(glslc, shaders, HERE / "resident.comp", Q6))
    flat, full = _split(_compile(glslc, shaders, HERE / "resident.comp", Q6 + " FULL_BANK=1"))
    pairs = ",\n".join("{" + ",".join(map(_array, headers)) + "}"
                       for headers in zip(src, dst, flat, strict=True))
    return ("static const U original[] = " + _array(original) + ";\n"
            "static const U direct[] = " + _array(direct) + ";\n"
            "static const U full_bank[] = " + _array(full) + ";\n"
            "static const Prefix prefixes[] = {\n" + pairs + "\n};\n")


def prepare(src, build, glslc):
    gen = build / "generated"
    for unit in [*HERE.parent.glob("*.hpp"), HERE.parent / "trunk.cpp"]:
        shutil.copyfile(unit, gen / unit.name)
    _apply(gen, "swell.patch")
    shutil.copyfile(HERE / "prefetch.hpp", gen / "prefetch.hpp")

    # Keep GGML's source and CMake build directory separate from the trunk.
    ggml = build / "ggml"
    vk = ggml / "src/ggml-vulkan"
    if not ggml.exists():
        shutil.copytree(src / "ggml", ggml)
        (ggml / "ggml.pc.in").write_text("# Local build only\n", encoding="utf8")
    else:
        for name in ("ggml-vulkan.cpp", "ggml-vulkan-types.h"):
            shutil.copyfile(src / "ggml/src/ggml-vulkan" / name, vk / name)
    _apply(vk, "vulkan.patch")

    shaders = vk / "vulkan-shaders"
    for name, shader, defines, optimize in [
        ("reduce", "reduce", "", True),
        ("shared", "reduce", "SHARED_EXPERT=1", True),
        ("q8", "q8", Q8, False),
        ("dense", "dense", Q8, False),
        ("hc", "hc", f"DATA_A_Q8_0=1 {ACC} {HALF} {OUT}", False),
        ("norm", "norm", "", True),
        ("conv", "conv", "", False),
        ("routing", "routing", "A_TYPE=uint D_TYPE=uint USE_SUBGROUPS=1", True),
        ("swiglu", "swiglu", "QBLOCK_X4=1", True),
        ("swiglu_subgroup", "swiglu", "QBLOCK_X4=1 USE_SUBGROUPS=1", True),
        ("gdn", "gdn", "FLOAT_TYPE=float USE_SUBGROUP_ADD=1 USE_SUBGROUP_CLUSTERED=1", True),
        ("transfer", "transfer", "", False),
    ]:
        words = _compile(glslc, shaders, HERE / (shader + ".comp"), defines, optimize)
        folder = gen if name == "transfer" else vk
        (folder / f"zen_{name}.inc").write_text(", ".join(map(str, words)), encoding="utf8")
    (gen / "tidepack.inc").write_text(_resident(glslc, shaders), encoding="utf8")
    inc = gen / "fjord.inc"
    text = inc.read_text("utf8")
    for name in ("expand", "reduce"):
        (words,) = re.findall(r"static const U " + name + r"\[\] = \{([\d,]+)\};", text)
        text = text.replace(words, _compact(words, 56192, name == "expand"))
    inc.write_text(text, encoding="utf8")


def build_plugin(build, runtime, glslc, jobs):
    # The stock DLLs are MSVC builds. Build only the replacement plugin here.
    out = build / "vulkan"
    subprocess.run(["cmake", "-S", build / "ggml", "-B", out, "-G", "Ninja",
                    "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl",
                    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON",
                    "-DGGML_BACKEND_DL=ON", "-DBUILD_SHARED_LIBS=ON", "-DGGML_CPU=OFF",
                    "-DGGML_BUILD_EXAMPLES=OFF", "-DGGML_BUILD_TESTS=OFF",
                    f"-DVulkan_GLSLC_EXECUTABLE={glslc.as_posix()}"], check=True)
    subprocess.run(["cmake", "--build", out, "--target", "ggml-vulkan",
                    "--parallel", str(jobs)], check=True)
    plugins = build / "plugins"
    plugins.mkdir(exist_ok=True)
    shutil.copyfile(out / "bin/ggml-vulkan.dll", plugins / "ggml-vulkan.dll")
    shutil.copyfile(runtime / "ggml-cpu-zen4.dll", plugins / "ggml-cpu-zen4.dll")
