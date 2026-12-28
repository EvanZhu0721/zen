"""CPU-only checks. No model, GPU driver, native build or Python packages needed."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import itertools
import re
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from build import NATIVE
from chain import generate
from native.kernels import shader
from policy import choose
from proposals import ScribeCopies
import weights
from zen import prefill, reply


class PrefillTests(unittest.TestCase):
    def test_fresh_forward_timing(self):
        def encode(text, size, ids, capacity):
            ids[2559] = 9
            return 2600

        def forward(ids, reset):
            self.assertTrue(reset)
            self.assertEqual((len(ids), ids[-1]), (2560, 9))

        trunk = SimpleNamespace(pi_encode=encode, pi_finish=lambda _: 0)
        b = SimpleNamespace(trunk=trunk, forward=forward, project=lambda *_: 23)
        ticks = [t for ms in [900] + [640] * 7 for t in (0, ms*10**6, (ms+1)*10**6)]
        with patch("time.perf_counter_ns", side_effect=ticks), redirect_stdout(StringIO()) as output:
            prefill(b, b"x"*2600)
        self.assertIn("warm median tokens=2560 forward_ms=640.00 tok/s=4000.0 first_token_ms=641.00",
                      output.getvalue())
        trunk.pi_finish = lambda _: 1
        with self.assertRaisesRegex(RuntimeError, "prefix reuse"):
            prefill(b, b"x"*2600)


class PolicyTests(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(choose([], 0, []), 3)
        self.assertEqual(choose([], 0, [(3, 0)] * 7), 3)
        self.assertEqual(choose([], 0, [(1, 0)] + [(3, 0)] * 7), 3)
        for depth in (1, 3):
            for hits in itertools.product(range(depth + 1), repeat=8):
                if depth == 3:
                    stay_long = hits.count(3) > 0 or hits.count(2) >= 2
                else:
                    stay_long = hits.count(1) >= 6
                history = [(depth, h) for h in hits]
                self.assertEqual(choose([], 0, history), 3 if stay_long else 1)

    def test_copy_agreement(self):
        text = b"abcdefghiabc"
        copies = ScribeCopies(len(text), lambda i: bytes([i]), tuple)
        copies.update(text)
        self.assertEqual(copies.unique("abc", 3), tuple(b"def"))
        copies.prompt_length += 3
        copies.update(text + b"xyz")
        self.assertIsNone(copies.unique("abc", 3))
        self.assertEqual(copies.take(b"abcd", 3), tuple(b"abc"))


class ScriptedBackend:
    """Script verifier rows to exercise the real host control flow."""
    def __init__(self, hits):
        self.trunk = self
        self.hits = iter(hits)
        self.widths = []
        self.trims = []
        self.direct = []
        self.stop = -1

    def set_width(self, width):
        return width == 4

    def pi_stop(self, token):
        return token == self.stop

    def piece(self, token):
        return b"x"

    echo_encode = staticmethod(tuple)

    def forward(self, ids, reset):
        return 100

    def project(self, output, compact):
        return output

    def propose(self, pending, reset):
        return 200 + len(self.widths) * 10

    def next_draft(self, prev):
        return prev + 1

    def issue_draft(self, ptr):
        return ptr

    def verify(self, batch, width, direct):
        self.widths.append(width)
        self.direct.append(direct)
        accepted = next(self.hits)
        yield from batch[1:1 + accepted]
        yield 900 + len(self.widths)
        raise AssertionError("read beyond the correction or bonus")

    def trim_main(self, n):
        self.trims.append(n)
        return True


class ChainTests(unittest.TestCase):
    def test_switches_and_rollbacks(self):
        b = ScriptedBackend([0] * 8 + [1] * 8 + [3])
        history = []
        out = list(generate(b, list(range(20)), 29, history))
        self.assertEqual(b.widths, [4] * 8 + [2] * 8 + [4])
        self.assertEqual(b.trims, [3] * 8)
        self.assertEqual(out[:9], [100] + list(range(901, 909)))
        self.assertEqual(out[-4:], [360, 361, 362, 917])
        self.assertEqual(history[-1], (3, 3))

    def test_direct_rejected(self):
        b = ScriptedBackend([0])
        b.piece = lambda i: b"<x>" if i == 100 else b"x"
        out = list(generate(b, [100, 4, 5, 6, 7, 8], 2, []))
        self.assertEqual(b.direct, [True])
        self.assertEqual(out, [100, 901])
        self.assertEqual(b.trims, [3])

    def test_utf8_reply(self):
        b = ScriptedBackend([3])
        b.pi_encode = lambda raw, n, ids, cap: 12
        b.pi_finish = lambda tools: 0
        pieces = iter([b"\xe2", b"\x82", b"\xac", b""])

        def next_piece(token, buf, size):
            buf.value = next(pieces)
            return len(buf.value)

        b.pi_piece = next_piece
        output = StringIO()
        with redirect_stdout(output):
            template = SimpleNamespace(render=lambda **kw: "test")
            answer = reply(b, template, [], 4, False)
        self.assertEqual(answer, "€")
        self.assertEqual(output.getvalue(), "€\n")

    def test_limit_rolls_back_unreturned_drafts(self):
        b = ScriptedBackend([3])
        history = []
        self.assertEqual(list(generate(b, [1] * 12, 2, history)), [100, 200])
        self.assertEqual(history, [(3, 1)])
        self.assertEqual(b.trims, [3])

    def test_stop_and_context(self):
        b = ScriptedBackend([3])
        b.stop = 201
        self.assertEqual(list(generate(b, [1] * 12, 6, [])), [100, 200, 201])
        self.assertEqual(b.trims, [2])
        b = ScriptedBackend([1])
        self.assertEqual(list(generate(b, [1] * 4094, 2, [])), [100, 200])
        self.assertEqual(b.widths, [2])
        with self.assertRaises(ValueError):
            list(generate(b, [1] * 4094, 3, []))


class LayoutTests(unittest.TestCase):
    def test_expert_headers(self):
        from pathlib import Path
        layout = (NATIVE / "placement.hpp").read_text("utf8")
        layers = re.search(r"layers\[31\]\s*=\s*\{([\d,]+)\}", layout)[1]
        mirrored = set(map(int, layers.split(",")))
        self.assertEqual(weights._MIRRORED, mirrored)
        path = Path("tiny-00001-of-00002.gguf")
        index = {"output.weight": dict(path=path, shape=(2048, 248320), type=8, offset=0)}
        for layer in range(41):
            for side in ("gate", "up", "down"):
                shape = (512, 2048, 256) if side == "down" else (2048, 512, 256)
                index[f"blk.{layer}.ffn_{side}_exps.weight"] = dict(
                    path=path, shape=shape, type=14 if layer in mirrored else 8, offset=0)
        with patch.object(weights, "tensors", return_value=index), \
             patch.object(Path, "stat", return_value=SimpleNamespace(st_size=1 << 30)):
            weights.validate(path)
            for layer, change, reason in [
                (0, dict(type=8), "Q6_K"),
                (40, dict(type=14), "Q8_0"),
                (0, dict(shape=(512, 2048, 256)), "layout"),
                (0, dict(offset=(1 << 30) - (210 << 20) + 1), "Truncated"),
            ]:
                with self.subTest(reason=reason), patch.dict(index[f"blk.{layer}.ffn_gate_exps.weight"], change):
                    with self.assertRaisesRegex(ValueError, reason):
                        weights.validate(path)

    def test_bank_order(self):
        rows = re.findall(r"\{([0-9,]+)\}", (NATIVE / "prior.hpp").read_text("utf8"))
        self.assertEqual(len(rows), 32)
        for row in rows[1:]:
            ids = list(map(int, row.split(",")))
            self.assertEqual(len(ids), 184)
            self.assertEqual(len(set(ids)), 184)
            self.assertTrue(all(0 <= i < 256 for i in ids))
        cuts = (NATIVE / "cuts.hpp").read_text("utf8").split("{")[1].split("}")[0]
        order = list(map(int, cuts.split(",")))
        self.assertEqual(Counter(order), {bank: 19 for bank in range(31)})
        self.assertEqual(sum(map(int, rows[0].split(","))) + 9 * 256 - 181 * 8, 6560)

    def test_generated_spirv(self):
        for code in (shader(True, stride=0), shader(True), shader(True, stride=256),
                     shader(False), shader(False, True)):
            self.assertEqual(code[:2], [0x07230203, 0x10300])
            offset = 5
            while offset < len(code):
                length = code[offset] >> 16
                self.assertGreater(length, 0)
                offset += length
            self.assertEqual(offset, len(code))

    def test_gguf_headers(self):
        # Construct two miniature headers with no tensor payload.
        from pathlib import Path
        with TemporaryDirectory() as temp:
            for i in (1, 2):
                path = Path(temp) / f"tiny-{i:05}-of-00002.gguf"
                header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
                entry = struct.pack("<Q1sIQQIQ", 1, str(i).encode(), 2, 32, i, 8, 0)
                path.write_bytes(header + entry)
            first = Path(temp) / "tiny-00001-of-00002.gguf"
            tensors = weights.tensors(first)
            self.assertEqual(tensors["2"]["shape"], (32, 2))
            self.assertEqual(tensors["1"]["offset"], 96)
            with self.assertRaisesRegex(ValueError, "output.weight"):
                weights.validate(first)
            with self.assertRaisesRegex(ValueError, "first"):
                weights.validate(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
