"""Audit aligned, complete return durations without inventing independent ranks."""

import argparse
import csv
import json
import sys

import numpy as np

from .model import Law


def audit(matrix, fit):
    a = np.asarray(matrix, dtype=float)
    if (
        a.ndim != 2
        or not (1 <= fit < len(a))
        or a.shape[1] == 0
        or not np.all(np.isfinite(a))
        or np.min(a) < 0
    ):
        raise ValueError(
            'need finite, nonnegative, equally wide rows, with a nonempty prefix and suffix'
        )
    history = a[:fit]
    suffix = a[fit:]
    result = {'fit': fit, 'test': len(suffix), 'width': a.shape[1]}
    for label, sample in [('worker', history.flatten()), ('group', history.max(axis=1))]:
        margin = float(Law.sample(sample).quantile(0.99))
        n = (suffix > margin).sum(axis=1)
        excess = np.maximum(0, suffix.max(axis=1) - margin)
        result[label] = dict(
            margin_s=margin,
            late_groups=int((n > 0).sum()),
            late_fraction=float((n > 0).mean()),
            exactly_one_late=int((n == 1).sum()),
            mean_late_seconds_per_offer=float(excess.mean()),
            worst_seconds=float(excess.max()),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--fit', type=int, required=True, help='number of initial complete groups used to fit P99'
    )
    args = p.parse_args()
    # Rows are ordered groups, without a header or identifying metadata.
    print(json.dumps(audit(list(csv.reader(sys.stdin)), args.fit), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
