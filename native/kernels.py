"""Generate SPIR-V 1.3 directly, with no SDK dependency."""
import struct


def words(s):
    b = s.encode() + bytes(4-len(s)%4)
    return struct.unpack('<%dI' % (len(b)//4), b)


def shader(lookup, down=False, stride=8):
    top, decorations, types, body = [], [], [], []
    serial = 0

    def ident():
        nonlocal serial
        serial += 1
        return serial

    def emit(section, opcode, *args):
        section.extend([((1+len(args))<<16) | opcode, *args])

    def declare(op, *args):
        i = ident()
        emit(types, op, i, *args)
        return i

    def op(code, ty, *args):
        i = ident()
        emit(body, code, ty, i, *args)
        return i

    pointers = {}
    def variable(storage, ty):
        if (storage,ty) not in pointers:
            pointers[storage,ty] = declare(32, storage, ty)
        ptr = pointers[storage,ty]
        i = ident()
        emit(types, 59, ptr, i, storage)
        return i

    emit(top, 17, 1)  # Shader
    glsl, main = ident(), ident()
    emit(top, 11, glsl, *words("GLSL.std.450"))
    emit(top, 14, 0, 1)
    void = declare(19)
    fn = declare(33, void)
    u, i32, f, boolean = declare(21,32,0), declare(21,32,1), declare(22,32), declare(20)
    v3, v4 = declare(23,u,3), declare(23,u,4)
    group, tid = variable(1,v3), variable(1,u)
    emit(decorations,71,group,11,26)
    emit(decorations,71,tid,11,29)
    emit(top,15,5,main,*words('main'),group,tid)
    emit(top,16,main,17,1 if lookup else 128,1,1)
    constants = {}

    def c(x):
        if x not in constants:
            k = constants[x] = ident()
            emit(types,43,u,k,x)
        return constants[x]

    def pair(t, stride, base):
        array = declare(29, t)
        block = declare(30, array)
        emit(decorations, 71, array, 6, stride)
        emit(decorations, 71, block, 2)
        emit(decorations, 72, block, 0, 35, 0)
        buffers = [variable(12, block) for _ in range(2)]
        for j, buf in enumerate(buffers):
            emit(decorations, 71, buf, 34, 0)
            emit(decorations, 71, buf, 33, base+j)
        return (*buffers, declare(32, 12, t))

    source, cache, vector = pair(v4, 16, 0)
    state, ids, ptr = pair(u, 4, 2)

    def address(buf, index):
        return op(65, vector if buf in (source, cache) else ptr, buf, c(0), index)

    def load(index):
        return op(61, u, address(state, index))

    def put(index, value):
        emit(body, 62, address(state, index), value)

    def add(x, y):
        return op(128, u, x, y)

    def mul(x, y):
        return op(132, u, x, y)

    def inc(x, k=1):
        return add(x, c(k & 0xffffffff))

    def select(pred, x, y):
        return op(169, u, pred, x, y)

    emit(body, 54, void, main, 0, fn)
    block = ident()
    emit(body, 248, block)
    if lookup:
        # A single invocation owns the map. Zero means absent in both directions.
        step = inc(load(c(32)))
        first_dynamic = load(c(36))
        length = op(130, u, load(c(35)), inc(first_dynamic, -1))

        # Every bank has at least 16 rotating slots. One subtraction suffices.
        def wrap(index):
            return select(op(176, boolean, index, length), index, op(130, u, index, length))
        cursor = load(c(34))
        count = c(0)
        put(c(32), step)
        put(c(37), inc(load(c(37)), 16 if stride else 8))
        put(c(24), c(420))
        put(c(26), c(2))
        put(c(27), c(420))
        put(c(29), c(1))
        requests = []
        for k in range(16 if stride else 8):
            expert = op(61, u, address(ids, c(k%8 + (k//8)*stride)))
            valid = op(176, boolean, expert, c(256))
            slot = load(select(valid, inc(expert, 65), c(64)))
            put(inc(slot, 512), step)
            requests.append((expert, slot, valid))
        for k, (expert, slot, valid) in enumerate(requests):
            # Resident slots were protected before allocating. A second-row
            # duplicate now also sees any first-row allocation.
            if k >= 8:
                slot = load(select(valid, inc(expert, 65), c(64)))
            miss = op(167, boolean, valid, op(170, boolean, slot, c(0)))
            yes, end = ident(), ident()
            emit(body, 247, end, 0)
            emit(body, 250, miss, yes, end)
            emit(body, 248, yes)
            # At most fifteen slots can be protected before a miss. Choose the
            # oldest of sixteen consecutive candidates, preserving both rows.
            best = add(cursor, first_dynamic)
            age = load(inc(best, 512))
            for j in range(1, 16):
                s = add(wrap(inc(cursor, j)), first_dynamic)
                a = load(inc(s, 512))
                before = op(176, boolean, a, age)
                best, age = select(before, s, best), select(before, a, age)
            old = load(inc(best, 320))
            put(inc(old, 64), c(0))
            put(inc(best, 320), inc(expert))
            put(inc(best, 512), step)
            put(inc(expert, 65), best)
            # Resume after the chosen slot, skipping the newer entries before it.
            advance = wrap(inc(op(130, u, best, first_dynamic)))
            put(inc(count, 2816), expert)
            put(inc(count, 704), load(inc(best, 2880)))
            more = inc(count)
            emit(body, 249, end)
            emit(body, 248, end)
            # The top eight are distinct. Carry the slot and counters across
            # the branch in SSA instead of re-reading the updated map.
            ready = op(245, u, slot, block, best, yes)
            cursor = op(245, u, cursor, block, advance, yes)
            count = op(245, u, count, block, more, yes)
            block = end
            put(c(768 + k%8 + (k//8)*stride), load(inc(ready, 2880)))
        put(c(25), count)
        put(c(28), count)
        put(c(34), cursor)
        put(c(33), add(load(c(33)), count))
    else:
        # The first dispatch fills gate/up, the second only down. Each
        # projection has 53,760 uint4 vectors, or 420 workgroups of 128 lanes.
        g = op(61, v3, group)
        x, y = [op(81, u, g, j) for j in range(2)]
        z = c(2) if down else op(81, u, g, 2)
        lane = add(mul(x, c(128)), op(61, u, tid))
        src = add(mul(z, c(256)), load(inc(y, 2816)))
        dst = add(mul(z, load(c(35))), load(inc(y, 704)))
        a = address(source, add(mul(src, c(53760)), lane))
        b = address(cache, add(mul(dst, c(53760)), lane))
        emit(body, 62, b, op(61, v4, a))
    emit(body, 253)
    emit(body, 56)
    return [0x07230203, 0x10300, 0, serial+1, 0]+top+decorations+types+body


def write_header(path):
    with open(path, 'w', encoding='utf8') as out:
        for name, code in [('single', shader(True, stride=0)), ('route', shader(True)), ('wide', shader(True, stride=256)), ('fill', shader(False)),
                           ('fill_down', shader(False, True))]:
            print('static const unsigned', name, '[] = {', ','.join(map(str, code)), '};', file=out)
