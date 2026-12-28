"""Audit exact generation re-requests in complete, ordered, pseudonymous JSONL.

One 'retire' per immutable generation and scope, at loss of its last local
complete set. An 'intent' is logged independently before fallback selection.
Re-created artifacts must have a new episode ID. See SIGNAL_METHODS.md.
"""

import argparse
import json
import math


def audit(events, through, horizon=300):
    if horizon <= 0 or not math.isfinite(horizon) or not math.isfinite(through):
        raise ValueError('invalid observation window')
    retired = {}
    requested = set()
    confirmed = set()
    uncertain = set()
    prev = -math.inf
    for e in events:
        t = e['time']
        key = (e['scope'], e['generation'])
        if (
            not all(isinstance(x, str) and x for x in key)
            or not math.isfinite(t)
            or t < prev
            or t > through
        ):
            raise ValueError('invalid stream or order')
        prev = t
        if e['event'] == 'retire':
            if key in retired:
                raise ValueError('duplicate retirement')
            retired[key] = t
        elif e['event'] == 'intent':
            # Equal timestamps are ordered by the append-only event sequence.
            if key not in retired or t >= retired[key] + horizon:
                continue
            requested.add(key)
            status = e.get('verified_saving')
            if status is True:
                confirmed.add(key)
            elif status is None:
                uncertain.add(key)
            elif status is not False:
                raise ValueError('expected boolean or null')
        else:
            raise ValueError('invalid event')
    complete = {k for k, t in retired.items() if t + horizon <= through}
    n = len(complete)
    y = len(complete & confirmed)
    unknown = len((complete & uncertain) - confirmed)
    return dict(
        retired=len(retired),
        mature=n,
        censored=len(retired) - n,
        requested=len(complete & requested),
        confirmed=y,
        unresolved=unknown,
        request_fraction=len(complete & requested) / n if n else None,
        verified_fraction_bounds=[y / n, (y + unknown) / n] if n else None,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file')
    p.add_argument('--through', type=float, required=True, help='inclusive complete-log watermark')
    p.add_argument('--horizon', type=float, default=300)
    args = p.parse_args()
    with open(args.file) as f:
        print(json.dumps(audit(map(json.loads, f), args.through, args.horizon), sort_keys=True))
