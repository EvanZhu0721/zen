"""Initialize the single process-local Vulkan trunk and OpenCL output head."""
import atexit
import ctypes as c
import json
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
loader = os.add_dll_directory(str(lib))
trunk = c.CDLL(str(build / "trunk.dll"))
trunk.pi_pack.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
trunk.pi_pack.restype = None
program = cl.Program(ctx, (ROOT / "native/head.cl").read_text(encoding="utf8")).build()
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
trunk.report_draft.restype = trunk.close_pool.restype = None
atexit.register(trunk.close_pool)

x = cl.Buffer(ctx, mf.READ_ONLY, 4096 * 4)
y = cl.Buffer(ctx, mf.READ_WRITE, vocab * 4)
m = cl.Buffer(ctx, mf.READ_WRITE, vocab // 256 * 4)
selected = cl.Buffer(ctx, mf.READ_WRITE, (vocab+1)*4)


def forward(ids, reset):
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    ptr = trunk.forward(ids.ctypes.data, ids.size, reset, True)
    if not ptr:
        raise RuntimeError("missing final activation")
    return np.ctypeslib.as_array(ptr, shape=(2048,))


winner = program.winner
indices = cl.Buffer(ctx, mf.READ_WRITE, 256*4)
token = cl.Buffer(ctx, mf.WRITE_ONLY, 8)
one = np.empty(2, np.uint32)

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
    ids = np.ascontiguousarray(pending, dtype=np.int32)
    ptr = trunk.draft(ids.ctypes.data, ids.size, reset)
    if not ptr:
        raise RuntimeError("MTP state alignment")
    return issue_draft(ptr)


def project(hidden, compact):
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
four_x = cl.Buffer(ctx, mf.READ_ONLY, 4 * 2048 * 4)
four_qx = cl.Buffer(ctx, mf.READ_WRITE, 4 * 2048)
four_dx = cl.Buffer(ctx, mf.READ_WRITE, 4 * 64 * 4)
four_y = cl.Buffer(ctx, mf.READ_WRITE, 4 * vocab * 4)
four_m = cl.Buffer(ctx, mf.READ_WRITE, 4 * (vocab // 256) * 4)
four_ids = cl.Buffer(ctx, mf.READ_WRITE, 4 * (vocab + 1) * 4)
four_indices = cl.Buffer(ctx, mf.READ_WRITE, 4 * 256 * 4)
four_token = cl.Buffer(ctx, mf.WRITE_ONLY, 4 * 2 * 4)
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
_issue = trunk.pi_issue
_issue.argtypes = [c.POINTER(_Plan), c.POINTER(c.c_float)]
_issue.restype = c.c_int


def issue_draft(ptr):
    rc = _issue(_draft_plan, ptr)
    if rc:
        raise RuntimeError(f"OpenCL proposal failed ({rc})")
    return int(one[0])


def issue_four(ptr):
    rc = _issue(_four_plan, ptr)
    if rc:
        raise RuntimeError(f"OpenCL verification failed ({rc})")
    for result in four_host:
        one[:] = result
        yield int(one[0])


def verify(batch, width, direct):
    ptr = trunk.pi_direct(batch, width) if direct else trunk.forward(batch, width, False, False)
    if not ptr:
        raise RuntimeError("batch verification")
    if width == 4:
        yield from issue_four(ptr)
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
