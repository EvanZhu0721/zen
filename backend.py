"""Initialize the single process-local Vulkan trunk and OpenCL output head."""
import atexit
import ctypes as c
import json
import math
import secrets
import os
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np
import pyopencl as cl
import weights

from build import build_dir

lib = Path(os.environ["Q6_LLAMA"])
profile = os.environ.get("ZEN_PROFILE", "cove")
build = build_dir(profile)
plugins = lib
if profile == "swell":
    plugins = build / "plugins"
    # A background launcher can leave the PLE reader limited to one I/O at a time.
    priority = c.c_uint()
    process = c.c_void_p(-1)
    nt = c.windll.ntdll
    if not nt.NtQueryInformationProcess(process, 33, c.byref(priority), 4, None) and priority.value < 2:
        priority.value = 2  # ProcessIoPriority, normal
        status = nt.NtSetInformationProcess(process, 33, c.byref(priority), 4)
        if status:
            print(f"Could not restore normal I/O priority ({status})", file=sys.stderr)

ROOT = Path(__file__).resolve().parent
device = next((d for p in cl.get_platforms() for d in p.get_devices()
               if d.name == "gfx1100" and "7900 XTX" in d.board_name_amd), None)
if device is None:
    raise RuntimeError("No RX 7900 XTX exposed by the AMD OpenCL driver")
print("OpenCL", device.board_name_amd, file=sys.stderr, flush=True)
ctx = cl.Context([device])
queue = cl.CommandQueue(ctx)
os.environ.update(ZEN_CURRENT_GRAPH="1", ZEN_COPY_EDGES="1", ZEN_SDMA="1")
if os.environ.get("ZEN_Q6_DECODE") == "1":
    os.environ.update(ZEN_PIER_DENSE="1", ZEN_PIER_MOE="1", ZEN_PIER_GLU="1")
loader = os.add_dll_directory(str(lib))
trunk = c.CDLL(str(build / "trunk.dll"))
window = int(os.environ.get("ZEN_CONTEXT", "4096"))
requested_width = int(os.environ.get("ZEN_MAX_VERIFY", "4"))
if requested_width not in (4, 8):
    raise ValueError("Maximum verification width must be 4 or 8")
if requested_width == 8 and not hasattr(trunk, "pi_max_verify"):
    raise RuntimeError("Rebuild the Zen profile to enable eight-row verification")
os.environ["ZEN_VERIFY8"] = str(int(requested_width == 8))
if window != 4096:
    if not hasattr(trunk, "configure_context"):
        raise RuntimeError("Rebuild the Zen profile to enable long context")
    if not trunk.configure_context(window):
        raise ValueError(f"Unsupported context size {window}")
trunk.pi_pack.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
trunk.pi_pack.restype = None
temperature = float(os.environ.get("ZEN_TEMPERATURE", 0))
if not math.isfinite(temperature) or temperature < 0:
    raise ValueError("Temperature must be finite and nonnegative")
source = (ROOT / "native/head.cl").read_text(encoding="utf8")
lookahead = None
if os.environ.get("ZEN_ADAPTIVE") == "1":
    if window == 4096:
        from policy import DraftBudget
        lookahead = DraftBudget()
        os.environ["ZEN_PIN_PAIR"] = "1"
        source = "#define ZEN_ADAPTIVE\n" + source
    else:
        print("Using the history policy for long context.", file=sys.stderr)
if temperature:
    source += "\n" + (ROOT / "native/sample.cl").read_text(encoding="utf8")
program = cl.Program(ctx, source).build()
coarse, maxima = program.coarse, program.maxima
select_rows, refine = program.select_rows, program.refine
mf = cl.mem_flags
vocab = 248320
# Reserve the always-read head before Vulkan model buffers. Populate its
# device-only storage through short-lived OpenCL buffers.
resident = mf.READ_ONLY | mf.HOST_NO_ACCESS
scale = cl.Buffer(ctx, resident, vocab * 128)
hi = cl.Buffer(ctx, resident, vocab * 512)
lo = cl.Buffer(ctx, mf.READ_ONLY | mf.ALLOC_HOST_PTR | mf.HOST_WRITE_ONLY, vocab * 2048)
mapped, _ = cl.enqueue_map_buffer(queue, lo, cl.map_flags.WRITE, 0,
                                  (vocab, 2, 64, 16), np.int8, is_blocking=True)
for start in range(0, vocab, 8192):
    raw = weights.rows("output.weight", start, min(8192, vocab-start))
    scales = np.empty((len(raw), 128), np.uint8)
    high = np.empty((len(raw), 512), np.uint8)
    trunk.pi_pack(raw.ctypes.data, len(raw), scales.ctypes.data, high.ctypes.data,
                  mapped[start].ctypes.data)
    for buf, data in ((scale, scales), (hi, high)):
        stage = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=data)
        cl.enqueue_copy(queue, buf, stage, byte_count=data.nbytes,
                        dst_offset=start*data.strides[0]).wait()
mapped.base.release(queue).wait()
del mapped, raw, data, scales, high, stage
if temperature:
    # Full-vocabulary scans must not stream 485 MiB per step over PCIe.
    device_codes = cl.Buffer(ctx, resident, vocab * 2048)
    cl.enqueue_copy(queue, device_codes, lo, byte_count=vocab * 2048).wait()
    lo = device_codes


trunk.forward.argtypes = [c.c_void_p, c.c_int, c.c_bool, c.c_bool]
trunk.forward.restype = c.POINTER(c.c_float)
layer = build / "layer"
layer.mkdir(exist_ok=True)
name = "VK_LAYER_Q6_replay"
(layer / "replay.json").write_text(json.dumps({
    "file_format_version": "1.1.0",
    "layer": {"name": name, "type": "GLOBAL",
              "library_path": str(build / "trunk.dll"),
              "api_version": "1.3.0", "implementation_version": "1",
              "description": "Q6 local compute command reuse"}
}), encoding="utf8")
path_key = "VK_LAYER_PATH" if "VK_LAYER_PATH" in os.environ else "VK_ADD_LAYER_PATH"
keys = {path_key: str(layer), "VK_INSTANCE_LAYERS": name}
previous = {k: os.environ.get(k) for k in keys}
try:
    for k, v in keys.items():
        os.environ[k] = v + (os.pathsep + previous[k] if previous[k] else "")
    code = trunk.init(os.fsencode(os.environ["Q6_GGUF"]), os.fsencode(plugins))
finally:
    for k, v in previous.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
if code:
    raise RuntimeError(f"trunk.init returned {code}")

trunk.report_costs.restype = trunk.cache_report.restype = None
trunk.report_draft.restype = trunk.close_pool.restype = trunk.pi_clear.restype = None
atexit.register(trunk.close_pool)
max_verify = trunk.pi_max_verify() if requested_width == 8 else 4
if max_verify < requested_width:
    print("Using four verification rows to fit the long-context expert cache", file=sys.stderr)

x = cl.Buffer(ctx, mf.READ_ONLY, 4096 * 4)
y = cl.Buffer(ctx, mf.READ_WRITE, vocab * 4)
m = cl.Buffer(ctx, mf.READ_WRITE, vocab // 256 * 4)
selected = cl.Buffer(ctx, mf.READ_WRITE, (vocab+1)*4)


def forward(ids, reset):
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    ptr = trunk.forward(ids.ctypes.data, ids.size, reset, True)
    if not ptr:
        raise RuntimeError("missing final activation")
    if reset and max_verify == 8 and os.environ.get("ZEN_WARM_VERIFY") == "1":
        if trunk.pi_warm_verify() < 0:
            raise RuntimeError("Verification warmup could not restore the prompt")
    return np.ctypeslib.as_array(ptr, shape=(2048,))


winner = program.winner
indices = cl.Buffer(ctx, mf.READ_WRITE, 256*4)
token = cl.Buffer(ctx, mf.WRITE_ONLY, 8)
one = np.empty(2, np.uint32)
draft_signal = one.view(np.float32)


def draft_mass():
    return float(draft_signal[1])

# Every projection uses the same buffers on one in-order queue.
qx = cl.Buffer(ctx, mf.READ_WRITE, 4096)
dx = cl.Buffer(ctx, mf.READ_WRITE, 128 * 4)
quantize_x = program.quantize_x
quantize_x.set_args(x, qx, dx)
coarse.set_args(hi, scale, qx, dx, y)
refine.set_args(lo, scale, x, y, selected)
winner.set_args(y, selected, indices, token)
launch = cl.enqueue_nd_range_kernel
coarse_size = (vocab*64,)

# Both candidate lists survive until the first winner is known.
second_x = x.get_sub_region(8192, 8192)
second_y = cl.Buffer(ctx, mf.READ_WRITE, vocab * 4)
coarse_pair = program.coarse_pair
coarse_pair.set_args(hi, scale, qx, dx, y, second_y)
second_m = cl.Buffer(ctx, mf.READ_WRITE, vocab // 256 * 4)
second_selected = cl.Buffer(ctx, mf.READ_WRITE, (vocab+1)*4)
second_indices = cl.Buffer(ctx, mf.READ_WRITE, 256*4)
maxima.set_args(y, m, selected, second_y, second_m, second_selected)
select_rows.set_args(y, m, selected, np.float32(11), indices,
                     second_y, second_m, second_selected, second_indices)
second_refine = cl.Kernel(program, "refine")
second_win = cl.Kernel(program, "winner")
second_refine.set_args(lo, scale, second_x, second_y, second_selected)
second_win.set_args(second_y, second_selected, second_indices, token)

trunk.draft.argtypes = [c.c_void_p, c.c_int, c.c_bool]
trunk.draft.restype = trunk.forward.restype

# Bind the exact-prefix entry points before prefill, as in the Pi adapter.
for name in ("forward", "draft"):
    original, cached = getattr(trunk, name), getattr(trunk, "pi_" + name)
    cached.argtypes, cached.restype = original.argtypes, original.restype
    # A standalone prefill benchmark excludes MTP setup as before.
    if os.environ.get("ZEN_PREFILL_ONLY") != "1":
        setattr(trunk, name, cached)
trunk.pi_direct.argtypes = trunk.forward.argtypes[:2]
trunk.pi_direct.restype = trunk.next_draft.restype = trunk.forward.restype
trunk.pi_template.restype = c.c_char_p
trunk.pi_encode.argtypes = [c.c_char_p, c.c_int, c.c_void_p, c.c_int]
trunk.pi_piece.argtypes = [c.c_int, c.c_void_p, c.c_int]


@lru_cache(maxsize=512)
def piece(token):
    buf = c.create_string_buffer(64)
    size = trunk.pi_piece(int(token), buf, len(buf))
    return buf.raw[:size] if size > 0 else b""


def echo_encode(raw):
    ids = (c.c_int32 * (len(raw) + 1))()
    n = trunk.pi_encode(raw, len(raw), ids, len(ids))
    return tuple(ids[:n]) if n > 0 else ()


def coarse_scores(hidden):
    # Keep the upload event alive through the blocking read on this in-order queue.
    upload = cl.enqueue_copy(queue, x, hidden, is_blocking=False)
    launch(queue, quantize_x, (64,), (64,))
    launch(queue, coarse, coarse_size, (64,))
    return upload


def propose(pending, reset):
    if sampler:
        sampler.draft_position = sampler.position
    ids = np.ascontiguousarray(pending, dtype=np.int32)
    ptr = trunk.draft(ids.ctypes.data, ids.size, reset)
    if not ptr:
        raise RuntimeError("MTP state alignment")
    return issue_draft(ptr)


def project(hidden, compact):
    if sampler and compact:
        return sampler.pick(hidden.ctypes.data_as(trunk.forward.restype), 1, sampler.position)[0]
    upload = coarse_scores(hidden)
    launch(queue, maxima, (vocab,), (256,))
    launch(queue, select_rows, (65536,), (256,))
    return finish_scores(compact)


def finish_scores(compact):
    launch(queue, refine, (65536,), (64,))
    if compact:
        launch(queue, winner, (256,), (256,))
        cl.enqueue_copy(queue, one, token)
        return int(one[0])
    scores = np.empty(vocab, np.float32)
    cl.enqueue_copy(queue, scores, y)
    return scores


# Dedicated main-head bindings leave both the MTP head and pair path intact.
four_x = cl.Buffer(ctx, mf.READ_ONLY, max_verify * 2048 * 4)
four_qx = cl.Buffer(ctx, mf.READ_WRITE, max_verify * 2048)
four_dx = cl.Buffer(ctx, mf.READ_WRITE, max_verify * 64 * 4)
four_y = cl.Buffer(ctx, mf.READ_WRITE, max_verify * vocab * 4)
four_m = cl.Buffer(ctx, mf.READ_WRITE, max_verify * (vocab // 256) * 4)
four_ids = cl.Buffer(ctx, mf.READ_WRITE, max_verify * (vocab + 1) * 4)
four_indices = cl.Buffer(ctx, mf.READ_WRITE, max_verify * 256 * 4)
four_token = cl.Buffer(ctx, mf.WRITE_ONLY, max_verify * 2 * 4)
four_host = np.empty((4, 2), np.uint32)
four_quant = cl.Kernel(program, 'quantize_x')
four_quant.set_args(four_x, four_qx, four_dx)
four_coarse = program.four_coarse
four_coarse.set_args(hi, scale, four_qx, four_dx, four_y)
four_max = program.four_maxima
four_max.set_args(four_y, four_m, four_ids)
four_select = program.four_select_rows
four_select.set_args(four_y, four_m, four_ids, np.float32(11), four_indices)
four_refine = program.four_refine
four_refine.set_args(lo, scale, four_x, four_y, four_ids)
four_win = program.four_winner
four_win.set_args(four_y, four_ids, four_indices, four_token)


# Proposal and verification use the same in-order queue. The selected IDs
# and scratch logits are dead after the blocking winner read.
proposal_screen = program.proposal_screen
proposal_screen.set_args(hi, scale, qx, dx, y)
proposal_pick = program.proposal_pick
proposal_pick.set_args(y, selected)
proposal_win = program.proposal_win
proposal_win.set_args(y, selected, token)


# Use PyOpenCL's own loader for the queue, buffers and kernels it created.
_icd_path, = (Path(cl.__file__).resolve().parents[1] / "pyopencl.libs").glob("opencl-*.dll")
_icd = c.WinDLL(str(_icd_path))


class _Step(c.Structure):
    _fields_ = [('kernel', c.c_void_p), ('global_size', c.c_size_t*2), ('local_size', c.c_size_t*2)]


class _Plan(c.Structure):
    _fields_ = [(name, c.c_void_p) for name in
                ('queue', 'input', 'output', 'host', 'write', 'launch', 'read', 'finish')] + [
        ('rows', c.c_size_t), ('steps', _Step*6)]


def _plan(src, dst, host, *steps):
    api = (c.cast(fn, c.c_void_p) for fn in (_icd.clEnqueueWriteBuffer, _icd.clEnqueueNDRangeKernel,
                                            _icd.clEnqueueReadBuffer, _icd.clFinish))
    return c.pointer(_Plan(queue.int_ptr, src.int_ptr, dst.int_ptr, host.ctypes.data, *api, host.size//2,
                           (_Step*6)(*(_Step(k.int_ptr, (n, rows), (group, 1))
                                       for k, n, group, rows in steps))))


_draft_plan = _plan(x, token, one,
    (quantize_x, 64, 64, 1),
    (proposal_screen, vocab//4*32, 32, 1),
    (proposal_pick, 16384, 256, 1),
    (refine, 256*64, 64, 1),
    (proposal_win, 256, 256, 1))
_four_plan = _plan(four_x, four_token, four_host,
    (four_quant, 256, 64, 1),
    (four_coarse, vocab//4*32, 32, 1),
    (four_max, vocab, 256, 4),
    (four_select, 65536, 256, 4),
    (four_refine, 65536, 64, 4),
    (four_win, 256, 256, 4))
if max_verify == 8 and not temperature:
    eight_host = np.empty((8, 2), np.uint32)
    eight_coarse = program.eight_coarse
    eight_coarse.set_args(hi, scale, four_qx, four_dx, four_y)
    _eight_plan = _plan(four_x, four_token, eight_host,
        (four_quant, 512, 64, 1),
        (eight_coarse, vocab//4*32, 32, 1),
        (four_max, vocab, 256, 8),
        (four_select, 65536, 256, 8),
        (four_refine, 65536, 64, 8),
        (four_win, 256, 256, 8))
_issue = trunk.pi_issue
_issue.argtypes = [c.POINTER(_Plan), c.POINTER(c.c_float)]
_issue.restype = c.c_int


class Sampler:
    """Position-indexed Gumbel-max, shared by MTP and target verification."""
    def __init__(self, temp, seed):
        self.temperature = temp
        self.seed = seed
        self.position = 0
        self.draft_position = 0
        self.share = True
        self.shortlist = True
        self.x = cl.Buffer(ctx, mf.READ_ONLY, 8 * 8192)
        self.y = cl.Buffer(ctx, mf.READ_WRITE, 8 * vocab * 4)
        self.values = cl.Buffer(ctx, mf.READ_WRITE, 8 * 256 * 8)
        self.ids = cl.Buffer(ctx, mf.READ_WRITE, 8 * 256 * 4)
        self.out = cl.Buffer(ctx, mf.WRITE_ONLY, 8 * 8)
        self.partial, self.final = program.draw_partial, program.draw_final
        self.final.set_args(self.values, self.ids, self.out)
        self.plans = {}
        self.draft = program.draft_draw
        self.draft_plan = _plan(x, token, one,
            (quantize_x, 64, 64, 1),
            (proposal_screen, vocab//4*32, 32, 1),
            (proposal_pick, 16384, 256, 1),
            (refine, 256*64, 64, 1),
            (self.draft, 256, 256, 1))

    def propose(self, ptr):
        pos = self.draft_position
        self.draft_position += 1
        if not self.shortlist:
            return self.pick(ptr, 1, pos)[0]
        self.draft.set_args(y, selected, token, np.float64(self.temperature),
                            np.uint64(self.seed), np.uint64(pos))
        rc = _issue(self.draft_plan, ptr)
        if rc:
            raise RuntimeError(f"OpenCL sampled proposal failed ({rc})")
        return int(one[0])

    def pick(self, ptr, width, position):
        if width not in self.plans:
            host = np.empty((width, 2), np.uint32)
            # Two four-row tiles avoid register spills in an eight-row wave.
            tile = min(4, width)
            head = cl.Kernel(program, f"logits_{tile}")
            head.set_args(lo, scale, self.x, self.y)
            plan = _plan(self.x, self.out, host, (head, vocab*32, 32, width//tile),
                         (self.partial, 65536, 256, width), (self.final, 256, 256, width))
            self.plans[width] = head, host, plan
        head, host, plan = self.plans[width]
        self.partial.set_args(self.y, self.values, self.ids, np.float64(self.temperature),
                              np.uint64(self.seed), np.uint64(position))
        rc = _issue(plan, ptr)
        if rc:
            raise RuntimeError(f"OpenCL sampling failed ({rc})")
        result = host[:, 0].tolist()
        if max(result) >= vocab:
            raise RuntimeError("No finite logits")
        return result


sampler = None
if temperature:
    seed = int(os.environ["ZEN_SEED"]) if "ZEN_SEED" in os.environ else secrets.randbits(64)
    if not 0 <= seed < 2**64:
        raise ValueError("Seed must fit in uint64")
    sampler = Sampler(temperature, seed)


def issue_draft(ptr):
    if sampler and sampler.share:
        return sampler.propose(ptr)
    rc = _issue(_draft_plan, ptr)
    if rc:
        raise RuntimeError(f"OpenCL proposal failed ({rc})")
    return int(one[0])


def issue_wide(ptr, width):
    plan, results = (_four_plan, four_host) if width == 4 else (_eight_plan, eight_host)
    rc = _issue(plan, ptr)
    if rc:
        raise RuntimeError(f"OpenCL verification failed ({rc})")
    for result in results:
        one[:] = result
        yield int(one[0])


def verify(batch, width, direct):
    ptr = trunk.pi_direct(batch, width) if direct else trunk.forward(batch, width, False, False)
    if not ptr:
        raise RuntimeError("batch verification")
    yield from verified_scores(ptr, width)


def verified_scores(ptr, width):
    if sampler:
        yield from sampler.pick(ptr, width, sampler.position)
        return
    if width in (4, 8):
        yield from issue_wide(ptr, width)
        return
    rows = np.ctypeslib.as_array(ptr, shape=(2, 2048))
    # Keep B/3316's paired head. Stop refining as soon as a draft fails.
    upload = cl.enqueue_copy(queue, x, rows, is_blocking=False)
    launch(queue, quantize_x, (128,), (64,))
    launch(queue, coarse_pair, coarse_size, (64,))
    launch(queue, maxima, (vocab, 2), (256, 1))
    launch(queue, select_rows, (65536, 2), (256, 1))
    yield finish_scores(True)
    launch(queue, second_refine, (65536,), (64,))
    launch(queue, second_win, (256,), (256,))
    cl.enqueue_copy(queue, one, token)
    yield int(one[0])
