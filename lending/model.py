"""Exact finite-support group laws and lending decisions. All durations use seconds."""

from dataclasses import dataclass
from math import inf
import numpy as np


class Law:
    def __init__(self, x, p):
        order = np.argsort(x, kind='stable')
        self.x = np.asarray(x, dtype=float)[order]
        self.p = np.asarray(p, dtype=float)[order]
        assert len(self.x) and np.min(self.p) > -1e-12 and abs(self.p.sum() - 1) < 1e-10
        self.cdf = np.minimum(1, np.cumsum(np.maximum(0, self.p)))
        self.cdf[-1] = 1.0
        self.tail = np.r_[np.cumsum((self.x * self.p)[::-1])[::-1], 0.0]

    @classmethod
    def sample(cls, x):
        v, c = np.unique(x, return_counts=True)
        return cls(v, c / c.sum())

    def quantile(self, q):
        return self.x[np.searchsorted(self.cdf, q - 1e-13)]

    def after(self, b):
        # Strictly after deadline. A tie succeeds.
        i = np.searchsorted(self.x, np.asarray(b) + 1e-10, side='right')
        missed = np.where(i == 0, 1.0, 1.0 - self.cdf[i - 1])
        return missed, np.maximum(0, self.tail[i] - missed * b)

    def stalled(self, shock):
        prob, seconds = shock
        if prob == 0:
            return self
        return Law(np.r_[self.x, self.x + seconds], np.r_[self.p * (1 - prob), self.p * prob])


@dataclass(frozen=True)
class Group:
    worker: Law
    maximum: Law
    second: Law

    @classmethod
    def build(cls, x, width, domains, shock=(0, 0)):
        assert width % domains == 0 and width >= domains >= 1
        worker = Law.sample(x)
        f = worker.cdf
        # Each domain shares one draw. Stalls also affect every domain together.
        a = f**domains
        b = a if domains < width else a + domains * (1 - f) * f ** (domains - 1)

        def law(cdf):
            return Law(worker.x, np.diff(np.r_[0.0, cdf])).stalled(shock)

        second = law(b) if width > 1 else Law([0], [1])
        return cls(worker.stalled(shock), law(a), second)

    def exposure(self, lead, grace, spare=inf):
        # At the deadline a spare can begin activation. All original workers still drain.
        late, wait = self.maximum.after(lead)
        restart = self.maximum.after(lead + grace)[0]
        hit = np.zeros_like(late)
        if spare < inf:
            cutoff = lead + spare
            top = self.maximum.after(cutoff)
            runner = self.second.after(cutoff)
            wait = np.maximum(0, wait - top[1] + runner[1])
            hit = np.maximum(0, top[0] - runner[0])  # exactly one straggler at activation
            if spare <= grace:
                restart = self.second.after(lead + grace)[0]
            if spare == 0:
                late = self.second.after(lead)[0]
        return late, wait, restart, hit


@dataclass(frozen=True)
class Offer:
    seconds: float
    credit: float
    age: float  # -1 means the wait-only contract
    width: int = 8
    gang: int = 64
    ingress: float = 5.54
    grace: float = 1
    spare: float = inf

    def gain(self, lead):
        return self.width * self.credit * (self.seconds - self.ingress - lead)

    def loss(self, exposure, reload):
        _, wait, restart, _ = exposure
        return self.gang * (wait + restart * (self.age + reload) if self.age >= 0 else wait)


SLACK = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)


class Plan:
    """The plan can only see the fit distribution. All options keep the group P99 floor."""

    def __init__(self, law, width, grace, spare):
        self.law = law
        g = law.maximum
        self.floor = g.quantile(0.99)
        self.margins = np.unique(
            np.round(
                np.r_[
                    self.floor + np.array(SLACK), g.x, g.x - grace, g.x - spare if spare < inf else []
                ],
                10,
            )
        )
        self.margins = self.margins[self.margins >= self.floor - 1e-10]
        self.risks = law.exposure(self.margins, grace, spare)
        self.basic = {
            'none': None,
            'mean': g.tail[0],
            'worker': law.worker.quantile(0.99),
            'p99': self.floor,
            'union': law.worker.quantile(1 - 0.01 / width),
            'max': g.x[-1],
            'plus1': self.floor + 1,
        }

    def choose(self, offer, reload):
        value = offer.gain(self.margins) - offer.loss(self.risks, reload)
        i = int(value.argmax())
        moves = {
            k: (v if v is not None and offer.gain(v) > 1e-9 else None) for k, v in self.basic.items()
        }
        moves['veto'] = self.floor if value[0] > 1e-9 else None
        moves['priced'] = self.margins[i] if value[i] > 1e-9 else None
        # Post-hoc strong control: the same price calculation, with just two choices.
        end = max(self.floor, self.law.maximum.x[-1] - offer.grace)
        j = int(np.abs(self.margins - end).argmin())
        assert abs(self.margins[j] - end) < 1e-8
        pick = j if value[j] > value[0] else 0
        moves['pair'] = self.margins[pick] if value[pick] > 1e-9 else None
        moves['cliff'] = end if offer.gain(end) > 1e-9 else None
        return moves

    def fixed(self, offers, reload):
        # One constant extra margin for all windows and costs. No per-offer value veto.
        leads = self.floor + np.array(SLACK)
        first = offers[0]
        risk = self.law.exposure(leads, first.grace, first.spare)
        score = sum(
            np.where(o.gain(leads) > 1e-9, o.gain(leads) - o.loss(risk, reload), 0) for o in offers
        )
        return float(leads[score.argmax()])


def evaluate(group, offer, lead, reload, early=0):
    if lead is None:
        return dict(
            admit=0,
            lead='',
            credit_gpu=0.0,
            late=0.0,
            wait_s=0.0,
            restart=0.0,
            rollback_gpu=0.0,
            read_gpu=0.0,
            hit=0.0,
            net=0.0,
        )
    assert lead >= early and offer.gain(lead) > 0
    late, wait, fail, hit = map(float, group.exposure(lead - early, offer.grace, offer.spare))
    restart = fail if offer.age >= 0 else 0.0
    rollback = restart * offer.gang * max(0, offer.age)
    read = restart * offer.gang * reload
    gain = offer.gain(lead)
    return dict(
        admit=1,
        lead=lead,
        credit_gpu=gain,
        late=late,
        wait_s=wait,
        restart=restart,
        rollback_gpu=rollback,
        read_gpu=read,
        hit=hit,
        net=gain - wait * offer.gang - rollback - read,
    )
