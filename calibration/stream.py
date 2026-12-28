"""A single-pool shadow policy. Only current and previously arrived capacity are inputs."""

from collections import deque
from math import ceil, floor, isfinite
from operator import itemgetter


class Monitor:
    def __init__(self, horizon=6, width=8):
        if horizon < 1 or width < 1:
            raise ValueError('nonpositive horizon or group size')
        self.h = horizon
        self.width = width
        self.points = deque(maxlen=horizon + 1)
        self.mature = deque(maxlen=1000)
        self.tick = None

    def observe(self, tick, slack, emit=True):
        if self.tick is not None and tick <= self.tick:
            raise ValueError('duplicate or reversed tick')
        if slack < 0 or not isfinite(slack):
            raise ValueError('invalid slack')
        if self.tick is not None and tick != self.tick + 1:
            self.points.clear()
            self.mature.clear()
        self.tick = tick
        self.points.append(slack)
        if len(self.points) > self.h:
            self.mature.append((self.points[0], self.points[0] - min(self.points)))
        if not emit or len(self.mature) < 1000:
            return None
        # Stable sort, most recent first on ties.
        nearest = sorted(reversed(self.mature), key=lambda x: abs(x[0] - slack))[:300]

        def high99(rows):
            return sorted(map(itemgetter(1), rows))[ceil(0.99 * (len(rows) - 1))]

        by_size = sorted(x for x, d in self.mature)
        middle = (by_size[499] + by_size[500]) / 2
        same = [d for x, d in self.mature if (x <= middle) == (slack <= middle)]
        q = high99(self.mature)
        buffers = dict(
            w1000=q,
            local=high99(nearest),
            bin_1000=max(same) if len(same) >= 100 else max(d for x, d in self.mature),
            two_windows=max(q, max(d for x, d in list(self.mature)[-100:])),
        )
        return {
            k: max(0, (floor(slack) - ceil(round(v, 8))) // self.width) * self.width
            for k, v in buffers.items()
        }
