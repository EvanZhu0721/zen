"""Cove's live path. The backend owns both contexts for one sequence."""
from ctypes import c_int32

from policy import allow_eight, choose
from proposals import ScribeCopies

WINDOW = 4096
LONG_WINDOW = 131072
FULL_WINDOW = 262144 + 8192


def generate(b, ids, count, history):
    """Yield verified tokens, recording (draft depth, accepted drafts) per round."""
    model = b.trunk
    window = b.window
    if not ids or count < 1 or len(ids) + count > window or not model.set_width(4):
        raise ValueError("Invalid prompt, output budget or verification width")
    generation = b._zen_generation = object()
    first = b.project(b.forward(ids, True), True)
    pending = ids + [first]
    prefix = pending
    sampler = getattr(b, "sampler", None)
    if sampler:
        sampler.position += 1
    yield first
    if b._zen_generation is not generation:
        raise RuntimeError("Generation superseded")
    committed = 1
    max_verify = getattr(b, "max_verify", 4)
    budget = getattr(b, "lookahead", None)
    batch = (c_int32 * max_verify)()
    copies = ScribeCopies(len(ids), b.piece, b.echo_encode)
    while committed < count and not model.pi_stop(pending[-1]):
        batch[0] = pending[-1]
        direct = tail = None
        wide = len(ids) + committed + 3 <= window
        if wide:
            copies.update(prefix)
            direct = copies.suggest(prefix) if committed > 1 else copies.opening(prefix)
        if direct is not None:
            first, tail = direct[0], direct[1:]
        else:
            first = b.propose(pending, committed == 1)
            if wide:
                tail = copies.suggest(prefix, first)

        left = count - committed
        depth = 1
        if wide and left >= 3 and not model.pi_stop(first):
            if budget:
                mass = b.draft_mass() if direct is None else 1.
                depth = 1 if tail is None and budget.stop(1, mass, left) else 3
            else:
                depth = choose(prefix, first, history)
        batch[1] = first
        if depth == 3:
            for k in (2, 3):
                if tail is not None:
                    batch[k] = tail[k-2]
                else:
                    ptr = model.next_draft(batch[k - 1])
                    if not ptr:
                        raise RuntimeError("Recursive MTP state")
                    batch[k] = b.issue_draft(ptr)
                if budget and tail is None:
                    mass *= b.draft_mass()
                if model.pi_stop(batch[k]):
                    # Row two can be returned as the pair's verified bonus.
                    if k == 2:
                        depth = 1
                    break
                if budget and direct is None and (tail is None or k == 3) and budget.stop(k, mass, left):
                    depth = 1
                    break
            else:
                if max_verify == 8 and left >= 8 and allow_eight(history):
                    extra = copies.extend(batch[1:4])
                    if extra and not any(map(model.pi_stop, extra)):
                        batch[4:8] = extra
                        depth = 7

        width = depth + 1

        # The first mismatch is itself a verified output. A full match
        # earns the last row as a bonus. No speculative token bypasses this.
        pending = []
        for accepted, token in enumerate(b.verify(batch, width, direct is not None)):
            pending.append(token)
            if accepted == depth or token != batch[accepted + 1]:
                break
            if committed + len(pending) == count or model.pi_stop(token):
                accepted += 1
                break
        if len(pending) < width and not model.trim_main(width - len(pending)):
            raise RuntimeError("Main context rollback failed")
        history.append((depth, accepted))
        pending = pending[:count - committed]
        committed += len(pending)
        prefix.extend(pending)
        for token in pending:
            if sampler:
                sampler.position += 1
            yield token
            if b._zen_generation is not generation:
                raise RuntimeError("Generation superseded")
