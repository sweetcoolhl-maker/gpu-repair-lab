package main

import (
	"math"
	"sort"
)

func observedHistory(tr Trace) map[int]float64 {
	var past []float64
	history := map[int]float64{}
	order := append([]Ticket(nil), tr.tickets...)
	sort.Slice(order, func(i, j int) bool { return order[i].arrival < order[j].arrival })
	k := 0
	for _, r := range order {
		for k < len(tr.tickets) && tr.tickets[k].grant <= r.arrival+eps {
			x := tr.tickets[k]
			k++
			if x.ahead > 0 {
				past = append(past, x.grant-x.arrival)
			}
		}
		if len(past) > 0 {
			if len(past) > 10 {
				past = past[len(past)-10:]
			}
			z := append([]float64(nil), past...)
			sort.Float64s(z)
			history[r.id] = z[len(z)/2]
		}
	}
	return history
}

// Rounded pairs derived from SwapServe's ten public L1 switches.
// Include the positive part of the reported first-request penalty on entry.
// Repeating the slow first row is a stress, not a measured failure rate.
func actual(r Ticket, c Config) (float64, float64) {
	series := [10][2]float64{{1.593, 5.292}, {1.296, .801}, {1.306, .743}, {1.270, .808}, {1.302, .759}, {1.247, .827}, {1.321, .743}, {1.268, .788}, {1.369, .756}, {1.259, .787}}
	i := r.trial % len(series)
	switch c.mode {
	case "steady":
		i = 1 + r.trial%9
	case "first":
		if r.trial > 0 {
			i = 1 + (r.trial-1)%9
		}
	case "recurring", "padded", "combo", "combo_busy":
	default:
		return c.activate, c.release
	}
	return series[i][0], series[i][1]
}

func contract(r Ticket, history float64, c Config) (open, planned float64, ok bool) {
	guard := c.expected + .12
	switch c.policy {
	case "off":
		return 0, 0, false
	case "react", "drain":
		return r.arrival, math.Inf(1), true
	case "fixed5":
		planned = 5
	case "fixed10":
		planned = 10
	case "fixed20":
		planned = 20
	case "history", "guard_history":
		planned = history
	case "lend":
		open = 2
		planned = open + .5*(history-open)
	case "mean", "guard_mean":
		planned = r.mean
	case "budget_age", "budget", "budget8":
		// Post-pilot sensitivity, not an SLA. Shrink the read estimate
		// and allow 5.3 s to return the device even on the first switch.
		if c.policy == "budget8" && r.gpus > 8 {
			return 0, 0, false
		}
		guard = 5.3 + .12
		planned = .7 * (r.floor + r.elapsed)
		if c.policy == "budget_age" {
			planned /= float64(r.ahead)
		}
		planned -= r.elapsed
	case "age":
		if r.ahead > 0 {
			planned = (r.floor+r.elapsed)/float64(r.ahead) - r.elapsed
		}
	case "floor", "pressure", "guard", "demand":
		planned = r.floor
	case "oracle", "guard_oracle":
		planned = r.grant - r.arrival
	default:
		panic("unknown policy")
	}
	return r.arrival + open, r.arrival + planned - guard, planned > open+c.activate+guard+.25
}

func play(g Episode, history map[int]float64, c Config, m *Model, a *Account, o *Outcome) {
	jobs := make([]Job, len(g.stream))
	for i, x := range g.stream {
		jobs[i] = Job{input: x, ready: x.arrival}
	}
	engines := make([]Engine, c.regular, c.regular+len(g.offers)*c.borrow)
	for i := range engines {
		engines[i] = Engine{regular: true, begun: true, ready: g.lo, cut: math.Inf(1), plan: math.Inf(1)}
	}
	seats := c.seats()
	for _, x := range g.offers {
		open, plan, ok := contract(x, history[x.id], c)
		if !ok || seats < 1 || open >= x.grant-eps {
			a.skipped++
			continue
		}
		workers := c.borrow
		if workers > x.gpus {
			workers = x.gpus
		}
		for k := 0; k < workers; k++ {
			on, off := actual(x, c)
			w := Engine{ticket: x.id, open: open, grant: x.grant, activate: on, release: off, ready: open, cut: math.Min(plan, x.grant), plan: plan, draining: c.policy == "drain"}
			engines = append(engines, w)
		}
	}
	var q []*Job
	pos := 0
	host := 0.
	now := g.lo
	for {
		for pos < len(jobs) && jobs[pos].input.arrival <= now+eps {
			q = append(q, &jobs[pos])
			pos++
		}
		// First process release acknowledgments, then let regular workers
		// reclaim interrupted jobs before launching another borrowed batch.
		for i := c.regular; i < len(engines); i++ {
			w := &engines[i]
			if !w.begun && c.policy == "demand" && now+eps >= w.open && w.free == 0 {
				w.ready = now
			}
			if w.free > 0 || w.ready > now+eps {
				continue
			}
			if !w.begun {
				if c.policy == "demand" {
					if now+eps >= w.cut || now+c.activate+.25 >= w.plan {
						w.free = now
						a.skipped++
						continue
					}
					waiting := math.Inf(1)
					for _, j := range q {
						if !j.retry {
							waiting = math.Min(waiting, j.ready+.25)
						}
					}
					if waiting > now+eps {
						w.ready = math.Min(w.cut, waiting)
						continue
					}
				}
				if c.policy == "pressure" && len(q) == 0 {
					w.free = now
					a.skipped++
					continue
				}
				w.begun = true
				w.begin = now
				a.active++
				a.activation += w.activate
				a.link[w.ticket] += c.link * modelGB / 25
				w.ready = now + w.activate
				if w.ready > now+eps {
					continue
				}
			}
			if now+eps >= w.cut || len(w.pending) > 0 {
				w.ready = now
				evacuate(w, c, a, &host, &q)
			}
		}
		for i := range engines {
			w := &engines[i]
			if w.free > 0 || !w.begun || w.ready > now+eps || now+eps >= w.cut {
				continue
			}
			slots := c.batch
			if !w.regular {
				slots = seats
			}
			if len(q) == 0 && len(w.live) == 0 {
				continue
			}
			batch := append(make([]*Job, 0, slots), w.live...)
			if len(batch) < slots {
				waiting := q[:0]
				available := w.plan - now
				guarded := !w.regular && (c.policy == "budget" || c.policy == "budget8" || c.policy == "budget_age" || c.policy == "guard" || c.policy == "demand" || c.policy == "guard_oracle" || c.policy == "age" || c.policy == "guard_mean" || c.policy == "guard_history")
				for k, j := range q {
					if len(batch) == slots {
						waiting = append(waiting, q[k:]...)
						break
					}
					prompt := m.prefill[j.input.prompt]*c.slow + c.overhead
					if j.ready > now+eps || (!w.regular && j.retry) || (guarded && prompt > available) {
						waiting = append(waiting, j)
					} else {
						batch = append(batch, j)
						available -= prompt
					}
				}
				q = waiting
			}
			if len(batch) > 0 {
				runBatch(w, batch, now, c, m, a, &host)
			}
		}
		next := math.Inf(1)
		if pos < len(jobs) {
			next = jobs[pos].input.arrival
		}
		for i := range engines {
			w := &engines[i]
			if w.free > 0 {
				continue
			}
			if w.ready > now+eps {
				next = math.Min(next, w.ready)
			}
			if w.cut > now+eps {
				next = math.Min(next, w.cut)
			}
		}
		for _, j := range q {
			if j.ready > now+eps {
				next = math.Min(next, j.ready)
			}
		}
		if math.IsInf(next, 1) {
			break
		}
		now = next
	}
	if len(q) != 0 || math.Abs(host) > eps || pos != len(jobs) {
		panic("pending work not drained")
	}
	for i := range jobs {
		o.collect(&jobs[i])
	}
	for _, w := range engines[c.regular:] {
		if w.free == 0 {
			panic("unreleased loan")
		}
	}
}

type Score struct {
	empty         int
	typical, high float64
	Outcome
	offers, borrowers, misses, affected                 int
	gross, headroom, baseCost, delay, maxLate, meanLate float64
}

func replay(tr Trace, e []Episode, c Config, m *Model) Score {
	if c.regular < 1 || c.batch < 1 || c.batch > maxBatch {
		panic("invalid service")
	}
	a := account()
	hist := observedHistory(tr)
	var s Score
	for _, g := range e {
		play(g, hist, c, m, a, &s.Outcome)
	}
	s.Counters = a.Counters
	s.tailTTFT = pct(s.first, .99)
	s.tailEnd = pct(s.time, .99)
	s.tailGap = pct(s.gap, .99)
	var active []float64
	prev := 0.
	for _, r := range tr.tickets {
		s.baseCost += (r.end - r.arrival) * float64(r.gpus)
		if r.ahead > 0 {
			s.offers++
			n := c.borrow
			if n > r.gpus {
				n = r.gpus
			}
			used := a.timeInGap[r.id] / float64(n)
			if used < eps {
				s.empty++
			}
			if used > r.grant-r.arrival+eps {
				panic("time outside grant")
			}
			active = append(active, used)
			s.gross += (r.grant - r.arrival) * float64(n)
			on, off := actual(r, c)
			s.headroom += math.Max(0, r.grant-r.arrival-on-off) * float64(n)
		}
		free, had := a.ledger[r.id]
		if had {
			s.borrowers++
		}
		late := math.Max(0, free-r.grant)
		if late > eps {
			s.misses++
			s.meanLate += late
		}
		s.maxLate = math.Max(s.maxLate, late)
		grant := math.Max(math.Max(prev, r.grant)+a.link[r.id], free)
		if grant > r.grant+eps {
			s.affected++
		}
		s.delay += (grant - r.grant) * float64(r.gpus)
		prev = grant + (r.end - r.grant)
	}
	if s.misses > 0 {
		s.meanLate /= float64(s.misses)
	}
	s.typical = pct(active, .5)
	s.high = pct(active, .95)
	return s
}
