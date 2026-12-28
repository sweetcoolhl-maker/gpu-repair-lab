// Each lane serves the same arrivals with one permanent and at most one borrowed GPU.
// Loaded together with the original Vidur table reader in inference/engine/data.go.
package main

import (
	"encoding/csv"
	"math"
	"os"
	"sort"
)

const period = 1800.
const slots = 8

type Mode struct {
	name                    string
	start, retry, bandwidth float64
	restart, fail           bool
}

var modes = []Mode{
	{"warm", 1.2736475, .05, 0, false, false},
	{"drain2", 10, .05, 0, false, false},
	{"drain10", 10, .05, 0, false, false},
	{"pooled", 10, .05, 0, false, false},
	{"rebuild", 10, .05, 0, false, false},
	{"slow", 111.3, .05, 0, false, false},
	{"copy", 10, .05, 10, false, false},
	{"congested", 10, .05, .63, false, false},
	{"restart", 10, .5, 0, true, false},
	{"fail", 10, 0, 0, false, true},
	{"retry500", 10, .5, 0, false, false},
	{"instant", 0, 0, math.Inf(1), false, false},
}

type Req struct {
	Invocation
	done, delivered           int
	first, last, gap          float64
	copied, failed, withdrawn bool
	intervals                 []float64
}

func (r *Req) emit(now, step float64, n int, detail bool) {
	for n > 0 && r.done < r.delivered {
		skipped := minInt(n, r.delivered-r.done)
		r.done += skipped
		n -= skipped
		now += step * float64(skipped)
	}
	if n == 0 {
		return
	}
	if r.delivered == 0 {
		r.first = now + step
	} else {
		g := now + step - r.last
		r.gap = math.Max(r.gap, g)
		if detail {
			r.intervals = append(r.intervals, g)
		}
	}
	if n > 1 {
		r.gap = math.Max(r.gap, step)
		if detail {
			for k := 1; k < n; k++ {
				r.intervals = append(r.intervals, step)
			}
		}
	}
	r.last = now + step*float64(n)
	r.done += n
	r.delivered = r.done
	if r.done > r.output {
		panic("extra token")
	}
}
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

type Worker struct {
	active bool
	ready  float64
	live   []*Req
}

type Stats struct {
	arrivals, completed, tokens, good, strict, smooth, single, goodSingle, ttftMiss, tpotMiss, stall, queueFail, drop int
	recalls, retried, recovered, goodRetry, recomputed, duplicates                                                    int
	kv, lag, prefill, decode                                                                                          float64
}

func (s *Stats) account(r *Req) {
	if r.arrival < 0 || r.arrival >= period {
		return
	}
	s.arrivals++
	if r.failed {
		return
	}
	if r.delivered != r.output || r.first < r.arrival || r.last < r.first {
		panic("unfinished or invalid request")
	}
	s.completed++
	s.tokens += r.delivered
	ttft := r.first - r.arrival
	tpot := 0.
	if r.delivered > 1 {
		tpot = (r.last - r.first) / float64(r.delivered-1)
	} else {
		s.single++
	}
	if ttft > 2 {
		s.ttftMiss++
	}
	if tpot > .05 {
		s.tpotMiss++
	}
	if r.gap > .25 {
		s.stall++
	}
	if ttft <= 2 && tpot <= .05 {
		s.good++
		if r.delivered == 1 {
			s.goodSingle++
		}
		if r.gap <= .25 {
			s.smooth++
		}
	}
	if ttft <= .5 && tpot <= .015 {
		s.strict++
	}
}

func stream(src []Invocation, rate, phase float64) []Invocation {
	// Periodize the production offsets. Rotate traffic without moving the lease clock.
	cyc := (src[len(src)-1].arrival + 1) / rate
	shift := phase * cyc
	out := []Invocation{}
	for k := -2; k <= int(period/cyc)+2; k++ {
		for _, j := range src {
			j.arrival = j.arrival/rate + float64(k)*cyc - shift
			if j.arrival >= -300 && j.arrival < period {
				out = append(out, j)
			}
		}
	}
	return out
}

type Change struct {
	at float64
	on bool
}

func changes(prev, length, next int) []Change {
	out := []Change{}
	active := prev == 1
	for i := 0; i <= 6; i++ {
		on := i < length || (i == 6 && next == 1)
		if on != active {
			out = append(out, Change{float64(i) * 300, on})
		}
		active = on
	}
	return out
}

// Each worker launches a single nonpreemptible prompt or up to 16 decode
// iterations. A recall can stop decode after the current iteration.
func decode(w *Worker, t, stop float64, m *Model, s *Stats, detail bool) {
	n := 16
	context := 0
	for _, r := range w.live {
		n = minInt(n, r.output-r.done)
		context += r.prompt + r.done - 1
	}
	batch := len(w.live)
	dt := m.decode[batch][context/batch] + .0005
	if t+float64(n)*dt > stop {
		n = minInt(n, int(math.Ceil((stop-t)/dt)))
	}
	if n < 1 {
		panic("decode must progress")
	}
	keep := w.live[:0]
	for _, r := range w.live {
		r.emit(t, dt, n, detail)
		if r.done < r.output {
			keep = append(keep, r)
		}
	}
	w.live = keep
	w.ready = t + float64(n)*dt
	s.decode += w.ready - t
}

type Rescue struct {
	r     *Req
	ready float64
}

func kvSize(r *Req) float64 { return float64(((r.prompt+r.done-1+15)/16)*16) / 8192. }

// Optional estimate for the whole live batch. Only current KV size and
// remaining nonpreemptible work are visible to the decision.
type AllowTransfer func(inflight, gib float64) bool

func evacuate(w *Worker, t float64, c Mode, s *Stats, q *[]Rescue) {
	evacuateWith(w, t, c, s, q, nil)
}

func evacuateWith(w *Worker, t float64, c Mode, s *Stats, q *[]Rescue, allow AllowTransfer) {
	cur := math.Max(t, w.ready)
	if allow != nil && c.bandwidth > 0 {
		size := 0.
		for _, r := range w.live {
			size += kvSize(r)
		}
		if !allow(cur-t, size) {
			c.bandwidth = 0
		}
	}
	for _, r := range w.live {
		r.withdrawn = true
		if r.arrival >= 0 {
			s.recalls++
		}
		if c.fail {
			r.failed = true
			if r.arrival >= 0 {
				s.drop++
			}
			continue
		}
		if c.restart {
			if t < period {
				s.duplicates += r.done
			}
			r.done = 0
		} else if c.bandwidth > 0 {
			size := kvSize(r)
			cur += size / c.bandwidth
			if t < period {
				s.kv += size
			}
			r.copied = true
		} else {
			if t < period {
				s.recomputed += r.prompt + r.done - 1
			}
		}
		*q = append(*q, Rescue{r, cur + c.retry})
	}
	// Copy is serialized. The old GPU is not free during egress.
	if t < period {
		s.lag += cur - t
	}
	w.live = nil
	w.active = false
}

// A known expiry is observable. The next grant is not. Drain every
// borrowed worker, including those that will turn out to be renewed.
func admitAt(t, lead float64) float64 {
	if t < 0 && t >= -lead {
		return 0
	}
	if t < period && t >= period-lead {
		return period
	}
	return t
}

func serve(src []Invocation, prev, length, next int, c Mode, m *Model, detail bool, base int) (Stats, []Req) {
	return serveWith(src, prev, length, next, c, m, detail, base, nil, 0)
}
func serveWith(src []Invocation, prev, length, next int, c Mode, m *Model, detail bool, base int, allow AllowTransfer, lead float64) (Stats, []Req) {
	if c.name == "drain2" {
		lead = 2
	}
	if c.name == "drain10" {
		lead = 10
	}
	var stats Stats
	work := make([]Req, len(src))
	for i := range work {
		work[i].Invocation = src[i]
	}
	ws := make([]Worker, base*2)
	for i := range ws {
		ws[i] = Worker{active: i < base || prev == 1, ready: -300}
	}
	edges := changes(prev, length, next)
	waiting := []Rescue{}
	retried := []*Req{}
	head := 0
	inf := math.Inf(1)
	for {
		t := inf
		idx := -1
		for i := range ws {
			w := &ws[i]
			if !w.active {
				continue
			}
			when := w.ready
			if len(w.live) == 0 {
				at := inf
				if head < len(work) {
					at = work[head].arrival
				}
				if i < base && len(waiting) > 0 {
					at = math.Min(at, waiting[0].ready)
				}
				when = math.Max(at, when)
				if i >= base {
					when = admitAt(when, lead)
				}
			}
			if when < t {
				idx = i
				t = when
			}
		}
		if len(edges) > 0 && edges[0].at <= t {
			event := edges[0]
			edges = edges[1:]
			for k := base; k < len(ws); k++ {
				if event.on {
					ws[k] = Worker{active: true, ready: event.at + c.start}
				} else {
					evacuateWith(&ws[k], event.at, c, &stats, &waiting, allow)
				}
			}
			sort.SliceStable(waiting, func(i, j int) bool { return waiting[i].ready < waiting[j].ready })
			continue
		}
		if idx < 0 {
			break
		}
		w := &ws[idx]
		var r *Req
		if len(w.live) < slots && (idx < base || admitAt(t, lead) == t) {
			if idx < base && len(waiting) > 0 && waiting[0].ready <= t {
				r = waiting[0].r
				waiting = waiting[1:]
				if r.arrival >= 0 {
					stats.retried++
					retried = append(retried, r)
				}
			} else if head < len(work) && work[head].arrival <= t {
				r = &work[head]
				head++
				if t-r.arrival > 10 {
					if r.arrival >= 0 {
						stats.queueFail++
					}
					r.failed = true
					continue
				}
			}
		}
		if r != nil {
			if r.copied {
				r.copied = false
				// Destination can use the received cache immediately.
				w.ready = t
			} else {
				p := r.prompt
				if r.done > 0 {
					p += r.done - 1
				}
				dt := m.prefill[p] + .0005
				r.emit(t, dt, 1, detail)
				w.ready = t + dt
				stats.prefill += dt
			}
			if r.done < r.output {
				w.live = append(w.live, r)
			}
		} else {
			stop := inf
			if idx >= base && len(edges) > 0 {
				stop = edges[0].at
			}
			decode(w, t, stop, m, &stats, detail)
		}
	}
	for i := range work {
		stats.account(&work[i])
	}
	for _, r := range retried {
		var tmp Stats
		tmp.account(r)
		stats.recovered += tmp.completed
		stats.goodRetry += tmp.good
	}
	if stats.completed+stats.queueFail+stats.drop != stats.arrivals {
		panic("request conservation")
	}
	return stats, work
}

func writeDetail(name string, rows []Req) {
	f, e := os.Create(name)
	check(e)
	defer f.Close()
	out := csv.NewWriter(f)
	defer out.Flush()
	check(out.Write([]string{"start", "prompt", "output", "failed", "ttft", "latency", "max_gap", "itl_runs"}))
	for _, r := range rows {
		if r.arrival < 0 {
			continue
		}
		// Inter-token gaps are stored only in the temporary verifier input.
		itl := ""
		for i := 0; i < len(r.intervals); {
			j := i + 1
			for j < len(r.intervals) && r.intervals[j] == r.intervals[i] {
				j++
			}
			itl += fixed(r.intervals[i]) + "x" + fields(j - i)[0] + " "
			i = j
		}
		check(out.Write(fields(r.arrival, r.prompt, r.output, r.failed, r.first-r.arrival, r.last-r.arrival, r.gap, itl)))
	}
}

func row(s Stats) []string {
	return fields(s.arrivals, s.completed, s.tokens, s.good, s.strict, s.smooth, s.single, s.goodSingle,
		s.ttftMiss, s.tpotMiss, s.stall, s.queueFail, s.drop, s.recalls, s.retried, s.recovered, s.goodRetry, s.recomputed, s.duplicates, s.kv, s.lag)
}
