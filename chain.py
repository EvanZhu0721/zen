"""Cove's live path. The backend owns both contexts for one sequence."""
from ctypes import c_int32

from policy import choose
from proposals import ScribeCopies

WINDOW = 4096


def generate(b, ids, count, history):
    """Yield verified tokens, recording (draft depth, accepted drafts) per round."""
    model = b.trunk
    if not ids or count < 1 or len(ids) + count > WINDOW or not model.set_width(4):
        raise ValueError("Invalid prompt, output budget or verification width")
    first = b.project(b.forward(ids, True), True)
    pending = ids + [first]
    prefix = pending
    yield first
    committed = 1
    batch = (c_int32 * 4)()
    copies = ScribeCopies(len(ids), b.piece, b.echo_encode)
    while committed < count and not model.pi_stop(pending[-1]):
        batch[0] = pending[-1]
        direct = tail = None
        wide = len(ids) + committed + 3 <= WINDOW
        if wide:
            copies.update(prefix)
            direct = copies.suggest(prefix) if committed > 1 else copies.opening(prefix)
        if direct is not None:
            first, tail = direct[0], direct[1:]
        else:
            first = b.propose(pending, committed == 1)
            if wide:
                tail = copies.suggest(prefix, first)

        depth = choose(prefix, first, history) if wide else 1
        width = depth + 1
        batch[1] = first
        if depth == 3:
            if tail is not None:
                batch[2:4] = tail
            else:
                for k in (2, 3):
                    ptr = model.next_draft(batch[k - 1])
                    if not ptr:
                        raise RuntimeError("Recursive MTP state")
                    batch[k] = b.issue_draft(ptr)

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
        yield from pending
