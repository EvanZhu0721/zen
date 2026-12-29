"""Pack Q8_K in shared memory and match the CPU Q6_K dot reduction for resident experts."""
from struct import pack, unpack


def words(s):
    n = len(s) // 4 + 1
    return unpack(f"<{n}I", s.encode().ljust(4*n, b"\0"))


def shader(blocks):
    """Pack 256 values in a subgroup. Eight lanes then own one output row."""
    assert blocks in (2, 8)
    lanes = 32 if blocks == 2 else 16
    width = lanes * blocks
    vectors = 64 // lanes
    rows = 4096 // blocks
    top, ann, decl, body = [], [], [], []
    ids = iter(range(1, 65536))

    def emit(section, opcode, *args):
        section.extend([(1+len(args)) << 16 | opcode, *args])

    def typ(opcode, *args):
        t = next(ids)
        emit(decl, opcode, t, *args)
        return t

    def op(code, t, *args, section=body):
        v = next(ids)
        emit(section, code, t, v, *args)
        return v

    # Shader, GroupNonUniform, GroupNonUniformShuffle, packed 4x8 dot.
    for cap in (1, 61, 65, 6018, 6019):
        emit(top, 17, cap)
    emit(top, 10, *words("SPV_KHR_integer_dot_product"))
    std, main = next(ids), next(ids)
    emit(top, 11, std, *words("GLSL.std.450"))
    emit(top, 14, 0, 1)
    void, boolean = typ(19), typ(20)
    fn = typ(33, void)
    u, si, f = typ(21, 32, 0), typ(21, 32, 1), typ(22, 32)
    u3, f2, f4, i4 = typ(23, u, 3), typ(23, f, 2), typ(23, f, 4), typ(23, si, 4)
    constants, pointers = {}, {}

    def c(n, t=u):
        if (n, t) not in constants:
            bits = unpack("<I", pack("<f", n))[0] if t == f else n
            constants[n, t] = op(43, t, bits, section=decl)
        return constants[n, t]

    def ptr(storage, t):
        if (storage, t) not in pointers:
            pointers[storage, t] = typ(32, storage, t)
        return pointers[storage, t]

    def var(storage, t):
        return op(59, ptr(storage, t), storage, section=decl)

    def builtin(t, kind):
        v = var(1, t)
        emit(ann, 71, v, 11, kind)
        return v

    group, size, wave, local = (builtin(u3, 26), builtin(u, 36),
                                builtin(u, 40), builtin(u, 41))
    emit(top, 15, 5, main, *words("main"), group, size, wave, local)
    emit(top, 16, main, 17, width, 1, 1)

    def buffer(binding, t, stride=4):
        arr = typ(29, t)
        st = typ(30, arr)
        emit(ann, 71, arr, 6, stride)
        emit(ann, 71, st, 2)
        emit(ann, 72, st, 0, 35, 0)
        v = var(12, st)
        emit(ann, 71, v, 34, 0)
        emit(ann, 71, v, 33, binding)
        return v

    weights, x, dst, scale, routes = (buffer(0, u), buffer(1, f),
                                      buffer(2, f), buffer(3, f), buffer(5, u))
    pc = typ(30, *([u]*12))
    emit(ann, 71, pc, 2)
    for k in range(12):
        emit(ann, 72, pc, k, 35, k*4)
    params = var(9, pc)
    lds = var(4, typ(28, u, c(blocks*(64+2*lanes))))

    def read(buf, idx, t=u):
        return op(61, t, op(65, ptr(12, t), buf, c(0), idx))

    def push(k):
        return op(61, u, op(65, ptr(9, u), params, c(k)))

    def shared(idx):
        return op(65, ptr(4, u), lds, idx)

    def ext(t, code, *args):
        return op(12, t, std, code, *args)

    def add(a, b): return op(128, u, a, b)
    def mul(a, b): return op(132, u, a, b)
    def inc(a, n): return add(a, c(n)) if n else a
    def mask(a, m): return op(199, u, a, c(m))
    def shr(a, n): return op(194, u, a, c(n))
    def shl(a, n): return op(196, u, a, c(n))
    def bits(t, a): return op(124, t, a)
    def field(t, a, i): return op(81, t, a, i)
    def shuffle(a, n): return op(346, f, c(3), a, c(n))
    def dot(a, b): return bits(u, op(4450, si, bits(si, a), bits(si, b), 0))

    def precise(v):
        emit(ann, 71, v, 42)  # NoContraction
        return v

    def quotient(n, d):
        # Correct the device division with a fused residual before rounding.
        q = precise(op(136, f, n, d))
        r = precise(ext(f, 50, op(127, f, d), q, n))
        return precise(ext(f, 50, r, op(136, f, c(1, f), d), q))

    emit(body, 54, void, main, 0, fn)
    entry = next(ids)
    emit(body, 248, entry)
    tid = add(mul(op(61, u, wave), op(61, u, size)), op(61, u, local))
    lane = mask(tid, 7)
    grid = op(61, u3, group)
    row = add(mul(field(u, grid, 0), c(width//8)), shr(tid, 3))
    slot = field(u, grid, 1)
    token = add(push(10), field(u, grid, 2))
    expert = read(routes, add(mul(token, push(11)), slot))
    skip = op(170, boolean, expert, c(0xffffffff))
    route = add(shl(token, 3), slot)
    pack_start = mul(tid, c(vectors))
    src = add(mul(token if blocks == 8 else route, c(64*blocks)), pack_start)

    # One or two lanes per contiguous 16-component Q8 subblock. CPU's signed
    # peak negates both the scale and all bytes, including the sums. Using
    # positive magnitude cancels that sign even in the AVX2 correction.
    # GGML may bind activations on 4-byte boundaries. A vec4 storage buffer
    # would require 16-byte alignment, even when all four values are present.
    scalar = shl(src, 2)
    inputs = [op(80, f4, *(read(x, inc(scalar, 4*j+k), f) for k in range(4)))
              for j in range(vectors)]
    mags = [ext(f4, 4, v) for v in inputs]
    peak4 = ext(f4, 40, *mags[:2])
    if vectors == 4:
        peak4 = ext(f4, 40, peak4, ext(f4, 40, *mags[2:]))
    a, b, d, e = [field(f, peak4, j) for j in range(4)]
    peak = ext(f, 40, ext(f, 40, a, b), ext(f, 40, d, e))
    for j in (16, 8, 4, 2, 1) if lanes == 32 else (8, 4, 2, 1):
        peak = ext(f, 40, peak, shuffle(peak, j))
    zero = op(180, boolean, peak, c(0, f))
    inv = quotient(c(127, f), op(169, f, zero, c(1, f), peak))
    delta = op(169, f, zero, c(0, f), quotient(c(1, f), inv))
    total = c(0)
    for j, vec in enumerate(inputs):
        scaled = precise(op(142, f4, vec, inv))
        q = op(110, i4, ext(f4, 2, scaled))  # roundEven after FP32 multiply
        packed = c(0)
        for k in range(4):
            byte = mask(bits(u, field(si, q, k)), 255)
            packed = op(197, u, packed, shl(byte, k*8))
        total = add(total, dot(packed, c(0x01010101)))
        emit(body, 62, shared(inc(pack_start, j)), packed)
    if lanes == 32:
        total = add(total, op(346, u, c(3), total, c(1)))
    emit(body, 62, shared(inc(tid, blocks*64)), total)
    emit(body, 62, shared(inc(tid, blocks*64+width)), bits(u, delta))
    emit(body, 224, c(2), c(2), c(264))  # Workgroup AcquireRelease

    # 210-byte blocks are aligned in pairs. Load odd words through their
    # two aligned neighbours, including the last scale and FP16 multiplier.
    weight_row = add(mul(op(169, u, skip, c(0), expert), c(rows)), row)
    base = mul(weight_row, c(105*blocks//2))
    shift = shl(shr(lane, 2), 3)
    head, loop, cont, done = (next(ids) for _ in range(4))
    nxt, accumulated = next(ids), next(ids)
    if blocks == 8:
        emit(body, 249, head)
        emit(body, 248, head)
        pair = op(245, u, c(0), entry, nxt, cont)
        acc = op(245, f, c(0, f), entry, accumulated, cont)
        emit(body, 246, done, cont, 0)
        emit(body, 249, loop)
        emit(body, 248, loop)
        base = add(base, mul(pair, c(105)))
    else:
        pair, acc = c(0), c(0, f)

    for odd in (0, 1):
        start = inc(base, 52*odd)
        block = inc(shl(pair, 1), odd)

        def word(offset):
            index = add(start, offset)
            lo = read(weights, index)
            if not odd:
                return lo
            return op(197, u, shr(lo, 16), shl(read(weights, inc(index, 1)), 16))

        def signed_byte(w, offset):
            return bits(u, op(202, si, bits(si, w), offset, c(8)))

        s = [word(c(48+j)) for j in range(4)]
        h = ext(f2, 62, read(weights, inc(start, 52)))
        sub = mul(block, c(lanes))
        yd = bits(f, op(61, u, shared(inc(sub, blocks*64+width))))
        coeff = precise(op(133, f, field(f, h, odd), yd))
        value = c(0)
        for half in range(2):
            high = word(inc(lane, 32+half*8))
            low = [word(inc(lane, half*16+j*8)) for j in range(2)]
            for j in range(4):
                lo = mask(shr(low[j % 2], 4*(j//2)), 0x0f0f0f0f)
                hi = shl(mask(shr(high, 2*j), 0x03030303), 4)
                q6 = op(197, u, lo, hi)
                y = op(61, u, shared(inc(add(shl(block, 6), lane), half*32+8*j)))
                sc = signed_byte(s[2*half+j//2], inc(shift, 16*(j%2)))
                value = add(value, mul(sc, dot(q6, y)))

        # madd_epi16(bsums, scales) subtracts by 32-wide segment, not
        # by each lane's own four columns. This matters before FP32 FMA.
        corr = c(0)
        for j in (0, 1):
            ix = inc(shl(lane, 1), j)
            bs = op(61, u, shared(inc(add(sub, mul(ix, c(lanes//16))), blocks*64)))
            sc = signed_byte(word(inc(shr(ix, 2), 48)), shl(mask(ix, 3), 3))
            corr = add(corr, mul(bs, sc))
        val = bits(si, op(130, u, value, shl(corr, 5)))
        acc = precise(ext(f, 50, coeff, op(111, f, val), acc))
    if blocks == 8:
        emit(body, 83, f, accumulated, acc)
        emit(body, 249, cont)
        emit(body, 248, cont)
        emit(body, 128, u, nxt, pair, c(1))
        emit(body, 250, op(176, boolean, nxt, c(4)), head, done)
        emit(body, 248, done)
        acc = accumulated

    for jump in (4, 2, 1):
        acc = precise(op(129, f, acc, shuffle(acc, jump)))
    write, finish = next(ids), next(ids)
    leader = op(170, boolean, lane, c(0))
    emit(body, 247, finish, 0)
    emit(body, 250, leader, write, finish)
    emit(body, 248, write)
    # Preserve GGML's optional expert scale and -1 padding semantics.
    scaled, joined = next(ids), next(ids)
    fused = op(170, boolean, push(7), c(4))
    emit(body, 247, joined, 0)
    emit(body, 250, fused, scaled, joined)
    emit(body, 248, scaled)
    weighted = precise(op(133, f, acc, read(scale, slot, f)))
    emit(body, 249, joined)
    emit(body, 248, joined)
    result = op(245, f, acc, write, weighted, scaled)
    out = add(mul(route, c(rows)), row)
    emit(body, 62, op(65, ptr(12, f), dst, c(0), out), op(169, f, skip, c(0, f), result))
    emit(body, 249, finish)
    emit(body, 248, finish)
    emit(body, 253)
    emit(body, 56)
    return [0x07230203, 0x10300, 0, next(ids), 0] + top + ann + decl + body

def write_header(path):
    with path.open('w',encoding="utf8",newline="\n") as f:
        for name,n in (('q8_expand',8),('q8_reduce',2)):
            code=','.join(map(str,shader(n)))
            print('static const unsigned '+name+'[]={'+code+'};',file=f)
