"""Tabulate different milestones from the same borrower/trainer attempts."""

import json
from collections import defaultdict
from statistics import median
from .training.bridge import audit
from .fixture import save, HERE


def stages(folder):
    path = HERE / 'training/bridge.jsonl'
    audit(path, 5)
    groups = defaultdict(list)
    for raw in path.read_text().splitlines():
        x = json.loads(raw)
        rs = x['ranks']
        end = rs[-1]
        groups[x['scenario']].append(
            dict(
                drained=all(r['drained_at'] is not None for r in rs),
                reports=all(r['reported_at'] is not None for r in rs),
                current=all(r['receipt_epoch'] == x['epoch'] for r in rs),
                unlocked_before_finish=all(r['release_at'] is not None for r in rs),
                acquired=all(r['lock_at'] is not None for r in rs),
                backward=all(r['backward'] for r in rs),
                step=all(r['optimizer_end_at'] is not None for r in rs),
                last_rank_ms=(end['actual_unlock_at'] - end['drained_at']) / 1e6,
            )
        )
    summary = []
    for case, rows in sorted(groups.items()):
        counts = {key: sum(r[key] for r in rows) for key in rows[0] if key != 'last_rank_ms'}
        summary.append(
            dict(
                scenario=case,
                groups=len(rows),
                **counts,
                median_last_rank_drained_to_unlock_ms=round(median(r['last_rank_ms'] for r in rows), 3)
            )
        )
    save(folder, 'milestones.csv', summary)
