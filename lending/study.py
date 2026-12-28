"""Replay both clocks. CLI defaults to exact comparison with the versioned tables."""

import argparse
from dataclasses import dataclass
from itertools import product
from math import inf
from pathlib import Path
import tempfile

import numpy as np

from . import capacity, robustness
from .inputs import BASE, events, splits, reads, restart, save
from .model import Law, Offer, Group, Plan, evaluate


@dataclass(frozen=True)
class Case:
    name: str = 'base'
    split: str = 'mixed'
    width: int = 8
    domains: int = 8
    gang: int = 64
    ingress: float = 5.54
    egress: float = 4.20
    seen: float = 0
    actual: float = 0
    delay: float = 5
    early: float = 0
    grace: float = 1


def cases(inputs):
    yield Case()
    for tag in inputs:
        if tag != 'mixed':
            yield Case(tag, tag)
    for b, d in ((1, 1), (2, 2), (4, 4), (8, 1), (8, 2), (32, 32), (64, 64)):
        yield Case(f'w{b}_d{d}', width=b, domains=d)
    yield Case('small', gang=8)
    yield Case('4B', ingress=7.70, egress=5.59)
    yield Case('early', early=2)
    yield Case('no_grace', grace=0)
    yield Case('long_grace', grace=10)
    for p in (0.001, 0.005, 0.01, 0.02):
        yield Case(f'stable{p}', seen=p, actual=p)
        yield Case(f'unseen{p}', actual=p)
    yield Case('vanished', seen=0.005)
    yield Case('worse', seen=0.005, actual=0.02)


def native(inputs):
    for name, (train, test) in inputs.items():
        for q in (0.95, 0.99, 0.999, 1):
            margin = Law.sample(train).quantile(q)
            yield dict(
                split=name,
                fit=len(train),
                heldout=len(test),
                q=q,
                margin_us=margin,
                misses=int((test > margin).sum()),
                fraction=(test > margin).mean(),
                excess_us=np.maximum(test - margin, 0).mean(),
                longest_us=test.max(),
            )


def intact():
    for tag, values in reads().items():
        train, test = np.split(np.array(values), 2)
        for q in (0.50, 0.90, 0.99):
            for which, raw in [('rank', train.flatten()), ('full', train.max(axis=1))]:
                lead = Law.sample(raw).quantile(q)
                counts = (test > lead).sum(axis=1)
                rate = counts.sum() / test.size
                yield dict(
                    system=tag,
                    q=q,
                    unit=which,
                    lead=lead,
                    ranks_late=counts.sum(),
                    reads_late=(counts > 0).sum(),
                    read_fraction=(counts > 0).mean(),
                    iid=1 - (1 - rate) ** 8,
                    spare_helps=(counts == 1).sum(),
                    excess=np.maximum(test.max(axis=1) - lead, 0).mean(),
                )


def offers(c, spare):
    return [
        Offer(w, u, a, c.width, c.gang, c.ingress, c.grace, spare)
        for w, u, a in product((10, 12, 20, 30, 60, 120), (0.02, 0.1, 0.5, 1), (-1, 0, 30, 120, 600))
    ]


def distributions(c, data):
    a, b = data[c.split]
    center = np.median(a)

    def model(times, p):
        return Group.build(c.egress + (times - center) * 1e-6, c.width, c.domains, (p, c.delay))

    return model(a, c.seen), model(b, c.actual)


def decisions(c, fit, test, spare=inf):
    trials = offers(c, spare)
    history, future = np.split(np.array(restart()), 2)
    plan = Plan(fit, c.width, c.grace, spare)
    fixed = plan.fixed(trials, history.mean())
    for o in trials:
        moves = plan.choose(o, history.mean())
        moves['fixed'] = fixed if o.gain(fixed) > 1e-9 else None
        for k, b in moves.items():
            result = evaluate(test, o, b, future.mean(), c.early)
            yield dict(case=c.name, seconds=o.seconds, credit=o.credit, age=o.age, policy=k, **result)


def compress(rows):
    base = {(x['seconds'], x['credit'], x['age']): x for x in rows if x['policy'] == 'p99'}
    for policy in sorted({x['policy'] for x in rows}):
        by = [x for x in rows if x['policy'] == policy]
        for age in (-1, 0, 30, 120, 600, 'mix'):
            sel = [x for x in by if age == 'mix' or x['age'] == age]

            def avg(k):
                return float(np.mean([x[k] for x in sel]))

            other = [base[x['seconds'], x['credit'], x['age']] for x in sel]
            delta = np.array([x['net'] - y['net'] for x, y in zip(sel, other)])
            take = sum(x['admit'] for x in sel)
            yield dict(
                case=rows[0]['case'],
                policy=policy,
                age=age,
                n=len(sel),
                accepted=take,
                lead_s=(
                    next((x['lead'] for x in sel if x['admit']), '')
                    if policy not in ('priced', 'pair')
                    else ''
                ),
                late_per_offer=avg('late'),
                conditional=avg('late') * len(sel) / take if take else '',
                wait_s=avg('wait_s'),
                restart=avg('restart'),
                rollback_gpu=avg('rollback_gpu'),
                read_gpu=avg('read_gpu'),
                gross=avg('credit_gpu'),
                net=avg('net'),
                delta=delta.mean(),
                wins=(delta > 1e-8).sum(),
                losses=(delta < -1e-8).sum(),
                changes=sum(
                    x['admit'] != y['admit'] or x['admit'] and abs(x['lead'] - y['lead']) > 1e-8
                    for x, y in zip(sel, other)
                ),
                used=avg('hit'),
                rent=avg('seconds'),
            )


def spares(c, train, test, ref):
    # One compatible extra slot held through every offered window. Compare identical dispatch
    # and a reoptimized lead, never refunding the carrying cost on rejected offers.
    refs = {(x['policy'], x['age']): x for x in ref}
    for delay in (0, 0.25, 1, 5):
        for row in compress(list(decisions(c, train, test, delay))):
            if row['policy'] not in ('p99', 'worker', 'priced', 'fixed', 'pair'):
                continue
            gain = row['net'] - refs[row['policy'], row['age']]['net']
            yield dict(
                case=c.name,
                policy=row['policy'],
                age=row['age'],
                activation=delay,
                accepted=row['accepted'],
                hit=row['used'],
                late=row['late_per_offer'],
                restart=row['restart'],
                net_before_rent=row['net'],
                saved=gain,
                reserved=row['rent'],
                break_even=gain / row['rent'],
                net_full=row['net'] - row['rent'],
                increment_full=gain - row['rent'],
                increment_300=gain - 300,
            )


def run(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    arrays, env = capacity.run(cache, out)
    save(out, 'offsets', robustness.by_phase(arrays, env))
    blocks = events(cache)
    data = {tag: (a, b) for tag, a, b in splits(blocks)}
    save(out, 'influence', robustness.influence(blocks))
    save(
        out, 'history', robustness.limited(data, Case('finite', actual=0.005), distributions, decisions)
    )
    save(out, 'sleep', native(data))
    save(out, 'ranks', intact())
    summary, raw, reserve, metadata = [], [], [], []
    for c in cases(data):
        a, b = distributions(c, data)
        metadata.append(
            dict(
                **vars(c),
                fit_p99=a.maximum.quantile(0.99),
                test_p99=b.maximum.quantile(0.99),
                fit_max=a.maximum.x[-1],
                p99_miss=b.maximum.after(a.maximum.quantile(0.99) - c.early)[0].item(),
            )
        )
        rows = list(decisions(c, a, b))
        part = list(compress(rows))
        summary.extend(part)
        if c.name in ('base', 'stable0.005', 'unseen0.005', 'early', 'no_grace', 'w8_d1'):
            raw.extend(rows)
        if c.name in (
            'base',
            'stable0.005',
            'unseen0.005',
            'early',
            'no_grace',
            'w8_d1',
            'w64_d64',
            'w1_d1',
            'small',
            'mixed-transfer',
            'stock-transfer',
            'host-kv-transfer',
        ):
            reserve.extend(spares(c, a, b, part))
    save(out, 'cases', metadata)
    save(out, 'offers', raw)
    save(out, 'groups', summary)
    save(out, 'spares', reserve)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=BASE / '.lab/lending')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.out:
        run(args.cache, args.out)
        return
    with tempfile.TemporaryDirectory() as dest:
        run(args.cache, Path(dest))
        golden = BASE / 'lending/results'
        if sorted(x.name for x in golden.glob('*.csv')) != sorted(
            x.name for x in Path(dest).glob('*.csv')
        ):
            raise SystemExit('manifest mismatch')
        for x in sorted(Path(dest).glob('*.csv')):
            if x.read_bytes() != (golden / x.name).read_bytes():
                raise SystemExit('different: ' + x.name)
            print('verified', x.name, len(x.read_bytes().splitlines()) - 1)


if __name__ == '__main__':
    main()
