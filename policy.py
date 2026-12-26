"""Keep four rows until weak draft acceptance also pays for a graph switch."""


def choose(prefix, first, history):
    if not history:
        return 3
    depth = history[-1][0]
    sample = history[-8:]
    if len(sample) < 8 or any(d != depth for d, _ in sample):
        return depth
    # A width change re-records the graph. Keep a margin of two hits.
    if depth == 3:
        extra = sum(max(0, h - 1) for _, h in sample)
        return 1 if extra < 2 else 3
    return 3 if sum(h for _, h in sample) >= 6 else 1


def demo():
    """Synthetic acceptances only. No model, timings or recorded requests."""
    history = []
    print("round  depth  hits  next")
    for hits in [1] * 8 + [1, 0, 1, 1, 1, 0, 1, 1] + [2, 2, 1, 0]:
        depth = choose((), None, history)
        history.append((depth, hits))
        print(f"{len(history):5}  {depth:5}  {hits:4}  {choose((), None, history):4}")


if __name__ == "__main__":
    demo()
