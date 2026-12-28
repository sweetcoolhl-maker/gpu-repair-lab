package main

import (
	"math"
	"sort"
)

type Config struct {
	store, load, mode, policy                                                          string
	activate, release, expected, baseReserve, kvBW, hostKV, rate, slow, overhead, link float64
	regular, batch, borrow                                                             int
	migrate                                                                            bool
}

func (c Config) seats() int {
	// Reserve the full 8192 tokens for each active request. No output oracle.
	b := int(math.Floor(capacityGB - c.baseReserve - engineGB - modelGB))
	if b > c.batch {
		return c.batch
	}
	if b < 0 {
		return 0
	}
	return b
}

type Job struct {
	input                             Invocation
	done                              int
	first, last, maxGap, ready, cache float64
	retry, complete                   bool
}

func (j *Job) tokens(now float64, count int, dt float64) {
	if count < 1 || j.complete || j.done+count > j.input.output {
		panic("invalid output")
	}
	if j.done == 0 {
		j.first = now + dt
	} else {
		j.maxGap = math.Max(j.maxGap, now+dt-j.last)
	}
	if count > 1 {
		j.maxGap = math.Max(j.maxGap, dt)
	}
	j.last = now + float64(count)*dt
	j.done += count
	j.complete = j.done == j.input.output
}

type Engine struct {
	open, begin, grant, ready, cut, plan, free, activate, release float64
	ticket                                                        int
	regular                                                       bool
	draining                                                      bool
	begun                                                         bool
	pending, live                                                 []*Job
}
type Counters struct {
	active, interrupted, replayed, finished, tokens, skipped                                                      int
	loanBusy, occupiedInGap, occupied, inside, baseBusy, kvOut, peakKV, activation, teardown, hostPeak, copyUntil float64
}
type Outcome struct {
	slo []bool
	Counters
	n, met                     int
	tailTTFT, tailEnd, tailGap float64
	time, first, gap           []float64
}
type Account struct {
	timeInGap map[int]float64
	ledger    map[int]float64
	link      map[int]float64
	Counters
}

func account() *Account {
	return &Account{timeInGap: map[int]float64{}, ledger: map[int]float64{}, link: map[int]float64{}}
}

func (w *Engine) close(t float64, c Config, a *Account) {
	w.free = t + w.release
	a.occupied += w.free - w.begin
	a.occupiedInGap += math.Min(w.free, w.grant) - w.begin
	a.teardown += w.release
	a.ledger[w.ticket] = math.Max(a.ledger[w.ticket], w.free)
}

func kvSize(tokens int) float64 { return float64((tokens+15)/16*16) / kvPerGB }

// runBatch schedules the FCFS cohort to the next refill or interrupt.
// Prompt launches are atomic. Decode steps can yield after each token.
func runBatch(w *Engine, batch []*Job, t float64, c Config, m *Model, a *Account, liveHost *float64) {
	start := t
	cut := w.cut
	if w.draining {
		cut = math.Inf(1)
	}
	old := len(w.live)
	w.live = nil
	for _, j := range batch[old:] {
		if j.complete {
			panic("complete request reissued")
		}
		if j.cache > 0 {
			t += j.cache/c.kvBW + c.overhead
			*liveHost -= j.cache
			j.cache = 0
			continue
		}
		if t+eps >= cut {
			continue
		}
		p := j.input.prompt
		if j.done > 0 {
			p += j.done - 1
		}
		duration := m.prefill[p]*c.slow + c.overhead
		if j.done > 0 {
			a.replayed += p
		}
		j.tokens(t, 1, duration)
		t += duration
	}
	remaining := make([]*Job, 0, len(batch))
	for _, j := range batch {
		if !j.complete {
			remaining = append(remaining, j)
		}
	}
	for len(remaining) > 0 && t+eps < cut {
		minLeft := limit
		context := 0
		for _, j := range remaining {
			if j.done == 0 {
				panic("missing prefill")
			}
			context += j.input.prompt + j.done - 1
			if k := j.input.output - j.done; k < minLeft {
				minLeft = k
			}
		}
		b := len(remaining)
		meanKV := context / b
		// Re-evaluate attention cost at least every 16 synchronized tokens.
		interval := 16
		if c.mode == "token" {
			interval = 1
		}
		if minLeft > interval {
			minLeft = interval
		}
		dt := m.decode[b][meanKV]*c.slow + c.overhead
		if t+float64(minLeft)*dt > cut {
			minLeft = int(math.Ceil((cut - t) / dt))
		}
		if minLeft <= 0 {
			panic("no decode progress")
		}
		next := remaining[:0]
		for _, j := range remaining {
			j.tokens(t, minLeft, dt)
			if !j.complete {
				next = append(next, j)
			}
		}
		remaining = next
		t += float64(minLeft) * dt
		// Admit new prompts at most 16 decode steps apart until recall.
		if t+eps < w.cut && (len(remaining) < len(batch) || b < c.batch) {
			break
		}
	}
	peak := 0.
	for _, j := range batch {
		peak += kvSize(j.input.prompt + j.done)
	}
	if peak > float64(len(batch))+eps {
		panic("KV reservation exceeded")
	}
	if w.regular {
		a.baseBusy += t - start
	} else {
		a.peakKV = math.Max(a.peakKV, peak)
		a.loanBusy += t - start
		active := math.Max(0, math.Min(t, w.grant)-start)
		a.inside += active
		a.timeInGap[w.ticket] += active

		for _, j := range batch {
			if j.complete {
				a.finished++
				a.tokens += j.done
			}
		}
	}
	w.ready = t
	if t+eps < w.cut {
		w.live = remaining
	} else {
		w.pending = remaining
		for _, j := range remaining {
			if j.done > 0 {
				a.interrupted++
			}
			j.retry = true
		}
	}
}

// Called in event-time order. All borrowers in one episode share a single
// serialized transfer stream. Host cache stays pinned until base admission.
func evacuate(w *Engine, c Config, a *Account, liveHost *float64, queue *[]*Job) {
	t := w.ready
	for _, j := range w.pending {
		size := kvSize(j.input.prompt + j.done - 1)
		if j.done > 0 && c.migrate && *liveHost+size <= c.hostKV+eps {
			t = math.Max(t, a.copyUntil) + size/c.kvBW + c.overhead
			j.cache = size
			*liveHost += size
			a.kvOut += size
			a.link[w.ticket] += c.link * size / 25
			a.hostPeak = math.Max(a.hostPeak, *liveHost)
			a.copyUntil = t
		}
		j.ready = t
		*queue = append(*queue, j)
	}
	w.pending = nil
	w.close(t, c, a)
}

func pct(a []float64, p float64) float64 {
	if len(a) == 0 {
		return 0
	}
	x := append([]float64(nil), a...)
	sort.Float64s(x)
	return x[int(math.Ceil(p*float64(len(x))))-1]
}
func (o *Outcome) collect(j *Job) {
	if !j.complete || j.done != j.input.output || j.last < j.first {
		panic("output mismatch")
	}
	elapsed := j.last - j.input.arrival
	first := j.first - j.input.arrival
	tpot := 0.
	if j.done > 1 {
		tpot = (j.last - j.first) / float64(j.done-1)
	}
	o.n++
	ok := first <= 2 && tpot <= .1
	o.slo = append(o.slo, ok)
	if ok {
		o.met++
	}
	o.time = append(o.time, elapsed)
	o.first = append(o.first, first)
	o.gap = append(o.gap, j.maxGap)
}
