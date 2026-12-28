"""Test if trace-shaped work can actually use the idle GPUs.

The allocator sees only the pending set at launch, group and submission
time. Ground-truth runtime enters the evaluator after selection.
"""

import random
from joint_sim import EPS

QUANTA = (1, 5, 10, 30, 60)


def select(eligible, vc, match, capacity):
    # (submission, random tie, id, virtual cluster) with no durations.
    options = [key for key in eligible if not match or key[3] == vc]
    return [x[2] for x in sorted(options)[:capacity]]


def assign(stream, base, pool, match, seed):
    rng = random.Random(seed)
    ties = [rng.random() for _ in pool]
    selected = set()
    pending = []
    assignments = {}
    pos = 0
    for x in stream:
        # A nonpreemptive server can tell at arrival if the ticket must queue.
        # Break simultaneous launches by the same batch decision as the server.
        if base[x.i][0] <= x.time + EPS:
            continue
        while pos < len(pool) and pool[pos].submission <= x.time:
            pending.append(pos)
            pos += 1
        pending = [j for j in pending if pool[j].start > x.time and j not in selected]
        features = [(pool[j].submission, ties[j], j, pool[j].vc) for j in pending]
        jobs = select(features, x.vc, match, x.gpus)
        if jobs:
            assignments[x.i] = jobs
            selected.update(jobs)
    return assignments


def evaluate(stream, base, pool, chosen, dispatch):
    # Preserve the exact order of the baseline storage tickets. Reclaim
    # at shadow grant. A delayed rebind can block subsequent tickets.
    done = attempted = finished = progress = 0
    paid = affected = 0
    last = 0.0
    # A separate conservative sensitivity: one second to start and one
    # second to commit each finished quantum, including the final tail.
    credit = [0 for _ in QUANTA]
    for x in sorted(stream, key=lambda x: base[x.i][0]):
        grant, end = base[x.i]
        jobs = chosen.get(x.i, ())
        for j in jobs:
            candidate = pool[j]
            available = min(grant, candidate.start) - x.time
            assert available > 0
            attempted += 1
            for idx, seconds in enumerate(QUANTA):
                chunks = (candidate.duration + seconds - 1) // seconds
                if available + EPS >= 1 + candidate.duration + chunks:
                    credit[idx] += candidate.duration
                else:
                    credit[idx] += max(0, int((available - 1 + EPS) // (seconds + 1))) * seconds
            progress += min(available, candidate.duration)
            if candidate.duration <= available + EPS:
                done += 1
                finished += candidate.duration
        release = grant + (dispatch if jobs else 0)
        actual = max(release, last)
        last = actual + x.demand
        affected += last > end + EPS
        paid += max(0.0, last - end) * x.gpus
    return [
        len(chosen),
        attempted,
        done,
        finished,
        progress,
        progress - finished,
        affected,
        paid,
        finished - paid,
        progress - paid,
        *(v - paid for v in credit),
    ]
