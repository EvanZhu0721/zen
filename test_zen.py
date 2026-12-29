"""CPU-only checks. No model, GPU driver, native build or Python packages needed."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import itertools
import re
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from build import NATIVE
from chain import LONG_WINDOW, WINDOW, generate
from native.kernels import shader
from policy import DraftBudget, allow_eight, choose
from proposals import LeapCopies, ScribeCopies
import weights
from zen import main, prefill, reply


class PrefillTests(unittest.TestCase):
    def test_sampling_arguments(self):
        base = ["zen.py", "--model", "model", "--runtime", "runtime", "--check"]
        for opt, value in (("-t", "-0.5"), ("-t", "inf"), ("-t", "nan"), ("--seed", "-1"),
                           ("--seed", str(2**64)), ("--max-verify", "7")):
            with patch("sys.argv", base + [opt, value]), redirect_stderr(StringIO()), \
                 self.assertRaises(SystemExit) as stop:
                main()
            self.assertEqual(stop.exception.code, 2)
        with patch("sys.argv", base + ["-t", "0.7", "--seed", str(2**64-1), "--max-verify", "8"]), \
             patch("zen.check"), patch.dict("os.environ"), redirect_stdout(StringIO()):
            main()

    def test_q6_decode_is_opt_in(self):
        import os
        base = ["zen.py", "--model", "model", "--runtime", "runtime", "--check"]
        for opts in ([], ["--q6-decode"]):
            with patch("sys.argv", base + opts), patch("zen.check"), patch.dict(os.environ), redirect_stdout(StringIO()):
                os.environ.pop("ZEN_Q6_DECODE", None)
                main()
                self.assertEqual(os.environ.get("ZEN_Q6_DECODE"), "1" if opts else None)

    def test_context_budget(self):
        args = ["zen.py", "--model", "model", "--runtime", "runtime", "--check", "-n", "8200"]
        with patch("sys.argv", args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main()
        for size in ("128k", "131072", "256K", "262144", "270336"):
            with patch("sys.argv", args + ["--context", size]), patch("zen.check"), redirect_stdout(StringIO()):
                main()

    def test_prefetch_requires_swell(self):
        args = ["zen.py", "--model", "model", "--runtime", "runtime", "--expert-prefetch", "lend"]
        with patch("sys.argv", args), redirect_stderr(StringIO()) as error:
            with self.assertRaises(SystemExit) as stop:
                main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("--expert-prefetch requires --profile swell", error.getvalue())

    def test_swell_reserve(self):
        import os
        args = ["zen.py", "--model", "model", "--runtime", "runtime", "--check"]
        with patch("sys.argv", args + ["--profile", "swell", "--reserve-mib", "6912"]), \
             patch("zen.check"), patch.dict(os.environ), redirect_stdout(StringIO()):
            main()
            self.assertEqual(os.environ["ZEN_RESERVE_MIB"], "6912")
        for flags in (["--reserve-mib", "6912"], ["--profile", "swell", "--reserve-mib", "3000"],
                      ["--profile", "swell", "--reserve-mib", "3072", "--context", "256k"],
                      ["--profile", "swell", "--reserve-mib", "8193"]):
            with patch("sys.argv", args + flags), redirect_stderr(StringIO()) as errors, \
                 self.assertRaises(SystemExit):
                main()
            self.assertIn("--reserve-mib requires", errors.getvalue())

    def test_prefix_cache_mode(self):
        import os
        args = ["zen.py", "--model", "model", "--runtime", "runtime", "hello"]
        for flags, expected in (([], "1"), (["--no-prefix-cache"], "0")):
            with patch("sys.argv", args + flags), patch("zen.check"), patch.dict(os.environ), \
                 patch.dict("sys.modules", backend=SimpleNamespace(trunk=None)), \
                 patch("zen.render_template"), patch("zen.reply"):
                main()
                self.assertEqual(os.environ["Q6_PI_CACHE"], expected)
        with patch("sys.argv", args + ["--warm-verify", "--max-verify", "8", "--no-prefix-cache"]), \
             redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            main()
        self.assertIn("requires the prefix cache", errors.getvalue())

    def test_long_prompt_file(self):
        from pathlib import Path
        with TemporaryDirectory() as folder:
            path = Path(folder) / "prompt.txt"
            text = "长文\n" * 16000
            path.write_text(text, encoding="utf-8-sig")
            args = ["zen.py", "--model", "model", "--runtime", "runtime", "--context", "128k",
                    "--prompt-file", str(path)]
            with patch("sys.argv", args), patch("zen.check"), patch.dict("os.environ"), \
                 patch.dict("sys.modules", backend=SimpleNamespace(trunk=None)), \
                 patch("zen.render_template"), patch("zen.reply") as respond:
                main()
            self.assertEqual(respond.call_args.args[2], [{"role": "user", "content": text}])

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
        self.window = WINDOW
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


class ChatTests(unittest.TestCase):
    def test_retry_after_oversized_turn(self):
        import os
        seen = []
        b = ScriptedBackend([])
        b.sampler = None
        b.pi_finish = lambda tools: 0
        b.pi_piece = lambda *args: 0
        b.pi_encode = lambda raw, n, ids, cap: -n if n > cap else n

        def render(messages, **kw):
            seen.append([m["content"] for m in messages])
            return "".join(seen[-1])

        long = "x" * WINDOW
        args = ["zen.py", "--model", "m", "--runtime", "r"]
        with patch("zen.check"), patch.dict(os.environ), patch.dict("sys.modules", backend=b), \
             patch("zen.render_template", return_value=SimpleNamespace(render=render)), \
             patch("builtins.input", side_effect=["keep", long, "retry", ""]), \
             patch("sys.argv", args), redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()):
            main()
            self.assertIn("4100", err.getvalue())
            self.assertEqual(seen[-1], ["keep", "", "retry"])
            with patch("sys.argv", args + [long]), self.assertRaisesRegex(ValueError, "4096"):
                main()

    def test_cancelled_turn_restores_history_and_draws(self):
        import os
        from unittest.mock import Mock
        for flags in ([], ["--profile", "swell", "--adaptive", "--q6-decode"]):
            b = SimpleNamespace(trunk=Mock(), queue=Mock(), sampler=SimpleNamespace(position=0, draft_position=0))
            seen = []

            def respond(backend, chat, messages, *args):
                seen.append([m["content"] for m in messages])
                if len(seen) == 2:
                    b.sampler.position = 21
                    b.sampler.draft_position = 23
                    raise KeyboardInterrupt
                if len(seen) == 3:
                    self.assertEqual((b.sampler.position, b.sampler.draft_position), (5, 5))
                b.sampler.position = 5
                return "answer"

            with patch("zen.check"), patch.dict(os.environ), patch.dict("sys.modules", backend=b), \
                 patch("zen.render_template"), patch("zen.reply", side_effect=respond), \
                 patch("builtins.input", side_effect=["keep", "drop", "retry", ""]), \
                 patch("sys.argv", ["zen.py", "--model", "m", "--runtime", "r"] + flags), \
                 redirect_stderr(StringIO()), redirect_stdout(StringIO()):
                main()
            b.trunk.pi_clear.assert_called_once()
            b.queue.finish.assert_called_once()
            self.assertEqual(seen[-1], ["keep", "answer", "retry"])


class ChainTests(unittest.TestCase):
    def test_short_raw_prompt_does_not_copy_an_incomplete_tail(self):
        for length in (1, 2):
            b = ScriptedBackend([])
            b.piece = lambda token: b"1"
            b.forward = lambda ids, reset: 50
            b.verify = lambda *args: iter([50])
            self.assertEqual(list(generate(b, [50] * length, 8, [])), [50] * 8)

    def test_tag_copy_requires_both_neighbors_in_prompt(self):
        pieces = [b"\n", b"</", b"tag", b">", b"X", b"<", b"=x"]
        prefix = [0, 1, 2, 3, 0, 4, 5, 2]
        for size, expected in ((1, None), (5, (3, 0))):
            copies = LeapCopies(size, pieces.__getitem__, tuple)
            copies.update(prefix)
            self.assertEqual(copies.suggest(prefix, 6), expected)

    def test_stop_after_each_observed_draft(self):
        for signals, width in (([.25], 2), ([.98, .2], 2), ([.98, .98, .1], 2), ([.98] * 3, 4)):
            b = ScriptedBackend([0])
            b.stop = 901
            b.lookahead = DraftBudget()
            it = iter(signals)
            b.draft_mass = it.__next__
            self.assertEqual(list(generate(b, list(range(20)), 6, [])), [100, 901])
            self.assertEqual(list(it), [])
            self.assertEqual(b.widths, [width])
            self.assertEqual(b.trims, [width - 1])

    def test_early_stop_consumes_only_emitted_draws(self):
        for mass, width in ((.25, 2), (.98, 4)):
            b = ScriptedBackend([0])
            b.sampler = SimpleNamespace(position=9)
            b.stop = 901
            b.lookahead = DraftBudget()
            b.draft_mass = lambda: mass
            self.assertEqual(list(generate(b, list(range(20)), 6, [])), [100, 901])
            self.assertEqual(b.widths, [width])
            self.assertEqual(b.sampler.position, 11)

    def test_cost_and_remaining_budget_affect_cutoff(self):
        self.assertTrue(DraftBudget(quad=50).stop(1, .95, 8))
        self.assertFalse(DraftBudget(quad=5).stop(1, .25, 8))
        self.assertFalse(DraftBudget().stop(1, .55, 4))
        self.assertTrue(DraftBudget().stop(1, .55, 3))

    def test_direct_copy_needs_no_confidence_read(self):
        b = ScriptedBackend([0])
        b.stop = 901
        b.lookahead = DraftBudget()
        b.piece = lambda i: b"<x>" if i == 100 else b"x"
        self.assertEqual(list(generate(b, [100, 4, 5, 6, 7, 8], 6, [])), [100, 901])
        self.assertEqual(b.direct, [True])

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
        self.assertEqual(b.trims, [1])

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
        self.assertEqual(history, [(1, 1)])
        self.assertEqual(b.trims, [1])

    def test_short_tail_never_requests_a_third_row(self):
        for limit in (2, 3):
            b = ScriptedBackend([1])
            b.next_draft = lambda token: self.fail("draft past useful width")
            self.assertEqual(list(generate(b, [1] * 12, limit, [])), [100, 200, 901][:limit])
            self.assertEqual(b.widths, [2])

    def test_superseded_stream_does_not_consume_a_sample(self):
        for taken in (1, 2):
            for width in (4, 8):
                b = ScriptedBackend([3, 3])
                b.sampler = SimpleNamespace(position=0)
                b.max_verify = width
                left = generate(b, [1] * 12, 9, [])
                list(itertools.islice(left, taken))
                right = generate(b, [2] * 12, 5, [])
                self.assertEqual(next(right), 100)
                seen = b.widths.copy()
                with self.assertRaisesRegex(RuntimeError, "superseded"):
                    next(left)
                self.assertEqual(b.widths, seen)
                self.assertEqual(b.sampler.position, taken + 1)
                self.assertEqual(len(list(right)), 4)
                self.assertEqual(b.sampler.position, taken + 5)

    def test_stop_and_context(self):
        b = ScriptedBackend([3])
        b.stop = 201
        self.assertEqual(list(generate(b, [1] * 12, 6, [])), [100, 200, 201])
        self.assertEqual(b.widths, [2])
        self.assertEqual(b.trims, [])
        b = ScriptedBackend([1])
        self.assertEqual(list(generate(b, [1] * 4094, 2, [])), [100, 200])
        self.assertEqual(b.widths, [2])
        with self.assertRaises(ValueError):
            list(generate(b, [1] * 4094, 3, []))

    def test_stop_seals_a_draft(self):
        for stop, width in ((200, 2), (201, 2), (202, 4)):
            b = ScriptedBackend([3])
            b.max_verify = 8
            b.stop = stop
            b.next_draft = lambda t: self.fail("called after stop") if t == stop else t+1
            with patch("chain.ScribeCopies.extend", side_effect=AssertionError("extended stop")):
                out = list(generate(b, [1]*12, 12, [(3, 3)]*2))
            self.assertEqual(out[-1], stop)
            self.assertEqual(b.widths, [width])

    def test_ambiguous_copy_and_promotion(self):
        copies = ScribeCopies(12, bytes, tuple)
        copies.update(list(range(12)) + list(range(5)))
        self.assertEqual(copies.extend([5, 6, 7]), (8, 9, 10, 11))
        copies.update(list(range(12)) + list(range(8)) + [1]*4 + list(range(5)))
        self.assertIsNone(copies.extend([5, 6, 7]))
        self.assertFalse(allow_eight([(3, 3)]))
        self.assertTrue(allow_eight([(3, 3)]*2))
        self.assertFalse(allow_eight([(7, 3)] + [(3, 3)]*2))
        self.assertTrue(allow_eight([(7, 3)] + [(3, 3)]*8))

    def test_eight_rows_roll_back_at_first_mismatch(self):
        for hits in range(8):
            b = ScriptedBackend([hits])
            b.max_verify = 8
            b.sampler = SimpleNamespace(position=11)
            history = [(3, 3)]*2
            with patch("chain.ScribeCopies.extend", return_value=(203, 204, 205, 206)):
                stream = generate(b, [1]*12, 9, history)
                out = list(itertools.islice(stream, hits+2))
            self.assertEqual(b.widths, [8])
            self.assertEqual(out, [100, *range(200, 200+hits), 901])
            self.assertEqual(b.sampler.position, 11+len(out))
            self.assertEqual(b.trims, [7-hits] if hits < 7 else [])
            self.assertEqual(history[-1], (7, hits))

    def test_copied_stop_or_short_budget_cannot_widen(self):
        for stop, limit in ((202, 12), (203, 12), (204, 12), (206, 12), (-1, 8)):
            b = ScriptedBackend([3])
            b.max_verify = 8
            b.stop = stop
            with patch("chain.ScribeCopies.opening", return_value=(200, 201, 202)), \
                 patch("chain.ScribeCopies.extend", return_value=(203, 204, 205, 206)):
                list(itertools.islice(generate(b, [1]*12, limit, [(3, 3)]*2), 3))
            self.assertEqual(b.direct, [True])
            self.assertEqual(b.widths, [4])

    def test_long_window_tail(self):
        b = ScriptedBackend([1])
        b.window = LONG_WINDOW
        prompt = [1] * (LONG_WINDOW - 2)
        self.assertEqual(list(generate(b, prompt, 2, [])), [100, 200])
        self.assertEqual(b.widths, [2])
        with self.assertRaises(ValueError):
            list(generate(b, prompt, 3, []))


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
