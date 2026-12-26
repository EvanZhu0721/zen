"""Read GGUF rows on CPU. For [width, height, experts], row = expert * height + y."""
from functools import lru_cache
from math import prod
from mmap import ACCESS_READ, mmap
import os
from pathlib import Path
import re
import struct

_BLOCKS = {14: (256, 210), 8: (32, 34)}  # GGML type -> elements, bytes
# Mirror selection must match native/placement.hpp (checked in test_zen.py).
_MIRRORED = set(range(40)) - {14, 18, 26, 29, 30, 35, 36, 38, 39}


def _shard(path):
    with path.open("rb") as f, mmap(f.fileno(), 0, access=ACCESS_READ) as data:
        def number(fmt):
            return struct.unpack("<" + fmt, data.read(struct.calcsize(fmt)))[0]

        def string():
            return data.read(number("Q")).decode()

        def skip(kind, count=1):
            if kind == 8:
                for _ in range(count):
                    data.seek(number("Q"), 1)
            elif kind == 9:
                for _ in range(count):
                    skip(number("I"), number("Q"))
            else:
                size = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)[kind]
                data.seek(count * size, 1)

        if data.read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError(f"Expected little-endian GGUF v2/v3: {path}")
        nt, nm, alignment = number("Q"), number("Q"), 32
        for _ in range(nm):
            key, kind = string(), number("I")
            if key == "general.alignment" and kind == 4:
                alignment = number("I")
            else:
                skip(kind)
        entries = {}
        for _ in range(nt):
            name = string()
            shape = tuple(number("Q") for _ in range(number("I")))
            entries[name] = dict(path=str(path), shape=shape, type=number("I"), offset=number("Q"))
        base = (data.tell() + alignment - 1) // alignment * alignment
        for info in entries.values():
            info["offset"] += base
        return entries


@lru_cache(maxsize=1)
def _index(path):
    split = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.gguf", path.name)
    if not split:
        return _shard(path)
    prefix, total = split.groups()
    entries = {}
    for i in range(1, int(total) + 1):
        entries.update(_shard(path.with_name(f"{prefix}-{i:05d}-of-{total}.gguf")))
    return entries


def tensors(path=None):
    """Index all shards of Q6_GGUF. Offsets are absolute within each file."""
    return _index(Path(path or os.environ["Q6_GGUF"]).resolve())


def rows(name, start=0, count=1):
    """Read packed Q6_K or Q8_0 rows as uint8[count, row_bytes]."""
    import numpy as np

    info = tensors()[name]
    width, *dims = info["shape"]
    if start < 0 or count < 0 or start + count > prod(dims):
        raise IndexError(f"Row range outside {name}")
    if info["type"] not in _BLOCKS:
        raise ValueError(f"Unsupported GGML type {info['type']} for {name}")
    block, size = _BLOCKS[info["type"]]
    if width % block:
        raise ValueError(f"Partial quantization block in {name}")
    stride = width // block * size
    with open(info["path"], "rb") as f:
        f.seek(info["offset"] + start * stride)
        return np.fromfile(f, np.uint8, count * stride).reshape(count, stride)




def validate(path):
    """Check the head and expert layouts before any fixed-size native reads."""
    split = re.search(r"-(\d{5})-of-\d{5}\.gguf$", path.name)
    if split and split[1] != "00001":
        raise ValueError("Pass the first GGUF shard")
    index = tensors(path)
    head = index.get("output.weight")
    if not head or head["type"] != 8 or head["shape"] != (2048, 248320):
        raise ValueError("Expected a Q8_0 output.weight [2048, 248320]")
    if Path(head["path"]).stat().st_size < head["offset"] + 248320 * 64 * 34:
        raise ValueError("Truncated output.weight")
    for layer in range(41):
        for side in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{side}_exps.weight"
            tensor = index.get(name)
            if not tensor or len(tensor["shape"]) != 3:
                raise ValueError(f"Missing expert tensor {name}")
            expected = (512, 2048, 256) if side == "down" else (2048, 512, 256)
            if tensor["shape"] != expected:
                raise ValueError(f"Unexpected expert layout in {name}")
            kind = tensor["type"]
            if layer in _MIRRORED and kind != 14:
                raise ValueError(f"Expected Q6_K in {name}")
            if layer == 40 and kind != 8:
                raise ValueError(f"Expected Q8_0 in {name}")
            if kind in _BLOCKS:
                block, size = _BLOCKS[kind]
                end = tensor["offset"] + prod(expected) // block * size
                if Path(tensor["path"]).stat().st_size < end:
                    raise ValueError(f"Truncated {name}")
