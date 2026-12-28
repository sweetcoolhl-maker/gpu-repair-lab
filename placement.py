"""Recovery placement before communicator creation. Slot indices are physical positions.
assignment[r] is the physical slot for logical rank r. Only empty slots can move.
"""

from functools import lru_cache
from itertools import permutations, combinations
import csv


def domains(parts):
    n = sum(map(len, parts))
    table = [None] * n
    for part in parts:
        group = frozenset(part)
        for slot in part:
            if not 0 <= slot < n or table[slot] is not None:
                raise ValueError('invalid partition')
            table[slot] = group
    return table


def options(read, inventory, empty, allowed=None):
    """inventory[i] contains logical shard indices on physical slot i.
    Caller filters to one committed (session, step, layout) generation.
    """
    groups = domains(read)
    n = len(groups)
    slots = frozenset(empty)
    if len(inventory) != n or not slots.issubset(range(n)) or any(inventory[i] for i in slots):
        raise ValueError('only empty replacements may move')
    visible = [set().union(*(inventory[j] for j in g)) for g in groups]
    return tuple(
        tuple(
            sorted(
                i
                for i in (slots if r in slots else (r,))
                if r in visible[i] and (allowed is None or i in allowed[r])
            )
        )
        for r in range(n)
    )


def choose(edges, policy='minimum'):
    """Small-group exact reference. Restrict to the few missing ranks after fixing singletons."""
    n = len(edges)
    if any(not s for s in edges):
        return None
    if policy == 'fixed':
        return tuple(range(n)) if all(i in edges[i] for i in range(n)) else None
    order = sorted(range(n), key=lambda r: (len(edges[r]), r)) if policy != 'first' else range(n)
    if policy in ('first', 'scarce'):
        used = set()
        out = [None] * n
        for r in order:
            choices = [i for i in edges[r] if i not in used]
            if not choices:
                return None
            out[r] = r if r in choices else choices[0]
            used.add(out[r])
        return tuple(out)
    if policy != 'minimum':
        raise ValueError(policy)

    @lru_cache(None)
    def best(pos, mask):
        if pos == n:
            return 0, ()
        r = order[pos]
        plans = []
        for slot in edges[r]:
            if mask & (1 << slot):
                continue
            tail = best(pos + 1, mask | (1 << slot))
            if tail is not None:
                plans.append((int(slot != r) + tail[0], (slot,) + tail[1]))
        return min(plans, default=None)

    v = best(0, 0)
    if v is None:
        return None
    out = [None] * n
    for r, i in zip(order, v[1]):
        out[r] = i
    return tuple(out)


def translated(parts, assignment):
    """Equivalent read cliques after rank launch, expressed as logical process IDs."""
    inverse = {slot: r for r, slot in enumerate(assignment)}
    return sorted(tuple(sorted(inverse[p] for p in g)) for g in parts)


def oracle(read, inventory, lost):
    # Separate implementation enumerating actual role permutations and donors.
    free = sorted(lost)
    optimal = None
    for dest in permutations(free):
        route = list(range(len(inventory)))
        for r, p in zip(free, dest):
            route[r] = p
        if all(
            any(r in inventory[i] for i in next(g for g in read if p in g))
            for r, p in enumerate(route)
        ):
            d = sum(r != p for r, p in enumerate(route))
            optimal = d if optimal is None else min(optimal, d)
    return optimal


def enumerate_cases(parse, path):
    n = 8
    configs = [(2, 1), (2, 2), (2, 4), (4, 1), (4, 2)]
    with path.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'save_factor save_jump load_factor load_jump mask lost global fixed first scarce minimum moves first_moves scarce_moves'.split()
        )
        for sf, sj in configs:
            writer = parse(sj, sf, n)
            for rf, rj in configs:
                read = parse(rj, rf, n)
                for mask in range(1 << n):
                    empty = {i for i in range(n) if mask >> i & 1}
                    inv = [set() if i in empty else g for i, g in enumerate(domains(writer))]
                    complete = len(set().union(*inv)) == n
                    assert (choose(options(writer, inv, empty), 'fixed') is not None) == complete
                    edges = options(read, inv, empty)
                    sol = [choose(edges, p) for p in ('fixed', 'first', 'scarce', 'minimum')]
                    for route in sol:
                        if route:
                            assert sorted(route) == list(range(n))
                            assert all(p in edges[r] for r, p in enumerate(route))
                    exact = sol[-1]
                    moves = sum(i != p for i, p in enumerate(exact)) if exact else None
                    # Missing a shard globally rules out every permutation.
                    if complete:
                        assert moves == oracle(read, inv, empty)
                    else:
                        assert not any(sol)
                    w.writerow(
                        [
                            sf,
                            sj,
                            rf,
                            rj,
                            mask,
                            len(empty),
                            int(complete),
                            *[int(p is not None) for p in sol],
                            moves,
                            *[sum(i != p for i, p in enumerate(r)) if r else None for r in sol[1:3]],
                        ]
                    )
    with path.open() as f:
        rows = [{k: int(v or 0) for k, v in row.items()} for row in csv.DictReader(f)]
    print('placement: total, globally complete, fixed, first, scarce, minimum, total moved roles')
    for name, subset in [
        ('all', rows),
        (
            'same',
            [
                z
                for z in rows
                if (z['save_factor'], z['save_jump']) == (z['load_factor'], z['load_jump'])
            ],
        ),
    ] + [('loss-' + str(i), [z for z in rows if z['lost'] == i]) for i in range(n + 1)]:
        print(
            name,
            len(subset),
            *(
                sum(r[k] for r in subset)
                for k in 'global fixed first scarce minimum moves first_moves scarce_moves'.split()
            )
        )
    assert not choose(((1,), (1,)))
    assert (
        choose(
            options([(0, 2), (1, 3)], [set(), {0, 1}, {2, 3}, set()], {0, 3}, [{i} for i in range(4)])
        )
        is None
    )
