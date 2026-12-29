"""Keep four rows until weak draft acceptance also pays for a graph switch."""


# P(first 1, 2 or 3 guesses survive) by observed stage and shortlist mass.
# Fit on 54 earlier traces with right censoring, before the crossover test.
_SURVIVAL = (
    (
        (0.758866, 0.647202, 0.555006), (0.310402, 0.220917, 0.197314),
        (0.307748, 0.223020, 0.177774), (0.416500, 0.301709, 0.179055),
        (0.512989, 0.333258, 0.243703), (0.664962, 0.487239, 0.330297),
        (0.758162, 0.522620, 0.379103), (0.969459, 0.824603, 0.698172),
    ),
    (
        (0.451379, 0.131483, 0.115429), (0.426496, 0.143091, 0.114060),
        (0.588747, 0.268396, 0.203885), (0.641153, 0.325289, 0.203391),
        (0.741248, 0.389124, 0.284325), (0.809067, 0.576676, 0.396789),
        (0.868972, 0.693443, 0.535875), (0.977955, 0.915411, 0.786916),
    ),
    (
        (0.452764, 0.091437, 0.057291), (0.593175, 0.301685, 0.117726),
        (0.723372, 0.422868, 0.214306), (0.740937, 0.477019, 0.280045),
        (0.822600, 0.604550, 0.387414), (0.844969, 0.674051, 0.471218),
        (0.901954, 0.748880, 0.626545), (0.984335, 0.926813, 0.859577),
    ),
)


class DraftBudget:
    """Minimize estimated milliseconds per emitted token, including rollback."""

    def __init__(self, pair=12.5141, quad=16.34965, start=.6949, step=.5124,
                 trim=.01525, survival=_SURVIVAL):
        # Price both choices after paying for all guesses already observed.
        self.short = {}
        for k, bins in enumerate(survival, 1):
            for capped in (False, True):
                row = []
                for first, second, third in bins:
                    bonus = 0 if capped else third
                    small = pair + start + (k-1)*step + trim*(1-first)
                    large = quad + start + 2*step + trim*(1-bonus)
                    row.append(small/(1+first) < large/(1+first+second+bonus))
                self.short[k, capped] = tuple(row)

    def stop(self, k, mass, left):
        return self.short[k, left == 3][min(7, int(8*mass))]


def choose(prefix, first, history):
    if not history:
        return 3
    depth = min(3, history[-1][0])
    sample = history[-8:]
    if len(sample) < 8 or any(d != depth for d, _ in sample):
        return depth
    # A width change re-records the graph. Keep a margin of two hits.
    if depth == 3:
        extra = sum(max(0, h - 1) for _, h in sample)
        return 1 if extra < 2 else 3
    return 3 if sum(h for _, h in sample) >= 6 else 1


def allow_eight(history):
    """Promote sustained hits. After a failed extension wait for fresh evidence."""
    if history and history[-1] == (7, 7):
        return True
    return (history[-2:] == [(3, 3), (3, 3)] and
            not any(d == 7 and h < 7 for d, h in history[-8:]))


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
