// SPDX-License-Identifier: Apache-2.0
package plugin

import (
	"math/rand"
	"reflect"
	"testing"
)

// Independent per-candidate rescan of every later request. No shape aggregation,
// cursors, witnesses or event indexes. Intended for tiny validation cases.
func brute(hs []host, q []demand) []int {
	hs = append([]host(nil), hs...)
	plan := []int{}
	for i, d := range q {
		best := choice{node: -1}
		for j, h := range hs {
			k := h.fit(d)
			if k < 0 {
				continue
			}
			c := choice{node: j, card: k, space: h.free, slot: h.slots[k]}
			after := h
			after.take(d, k)
			for _, later := range q[i+1:] {
				if h.fit(later) < 0 || after.fit(later) >= 0 {
					continue
				}
				alt := false
				for a := range hs {
					if a != j && hs[a].fit(later) >= 0 {
						alt = true
						break
					}
				}
				if !alt {
					c.loss++
				}
			}
			if c.better(best) {
				best = c
			}
		}
		if best.node < 0 {
			plan = append(plan, -1)
		} else {
			hs[best.node].take(d, best.card)
			plan = append(plan, 8*best.node+best.card)
		}
	}
	return plan
}
func small(model string, free int) host {
	return host{cpu: 32, cap: 32, mem: 32, free: free, cards: 1, slots: [8]int{free}, model: model}
}
func TestIndependent(t *testing.T) {
	r := rand.New(rand.NewSource(31))
	losses, wins := 0, 0
	for trial := 0; trial < 10000; trial++ {
		hs := make([]host, 1+r.Intn(6))
		for j := range hs {
			h := small([]string{"T4", "P100"}[r.Intn(2)], 250*r.Intn(5))
			h.cpu = r.Intn(33)
			h.mem = r.Intn(33)
			h.cards = 2
			h.slots[1] = 250 * r.Intn(5)
			h.free += h.slots[1]
			hs[j] = h
		}
		q := make([]demand, 2+r.Intn(10))
		for i := range q {
			d := demand{r.Intn(10), r.Intn(10), 1, 250 * (1 + r.Intn(4)), []string{"", "T4", "P100", "T4|P100"}[r.Intn(4)]}
			if r.Intn(8) == 0 {
				d.n = 2
				d.m = 1000
			}
			if i > 0 && r.Intn(5) == 0 {
				d = q[i-1]
			}
			q[i] = d
		}
		_, u := upper(hs, q)
		p := solve(hs, q, "pack", nil, false)
		w := solve(hs, q, "watch", nil, false)
		if w.milli < p.milli {
			losses++
		}
		if w.milli > p.milli {
			wins++
		}
		check(p.milli <= u && w.milli <= u)
		check(reflect.DeepEqual(w.plan, brute(hs, q)))
		for _, method := range []string{"active", "exact", "frontier", "eager"} {
			goal := p
			if method == "eager" {
				goal = w
			}
			if !reflect.DeepEqual(solve(hs, q, method, nil, false).plan, goal.plan) {
				t.Fatal(trial, method)
			}
		}
	}
	t.Logf("guard wins=%d losses=%d", wins, losses)
	check(losses > 0 && wins > 0)
}
func TestLastHostCounterexample(t *testing.T) {
	// Flexible 500 then 250 T4 and 1,000 on P100. All constrained
	// requests have one host. Saving both 250s loses 1,000.
	hs := []host{small("T4", 500), small("P100", 1000)}
	q := []demand{{1, 1, 1, 500, ""}, {1, 1, 1, 250, "T4"}, {1, 1, 1, 250, "T4"}, {1, 1, 1, 1000, "P100"}}
	check(solve(hs, q, "pack", nil, false).milli == 1500)
	check(solve(hs, q, "watch", nil, false).milli == 1000)
}
func TestReturn(t *testing.T) {
	// Two identical empty nodes return at waves 4 and 8. A flexible job
	// from the second host can consume the only compatible host of a T4 job.
	hs := []host{small("T4", 1000), small("P100", 1000)}
	q := []demand{{1, 1, 1, 1000, ""}, {1, 1, 1, 1000, "T4"}}
	owners := []home{{1, 1}, {0, 1}}
	for method, want := range map[string]int{"stale": 2000, "delta": 1000, "full": 1000, "hybrid": 0, "home": 0} {
		a := recoverBatch(nil, hs, q, owners, []int{-1, -1}, method)
		if a.curve[8] != want {
			t.Fatal(method, a.curve)
		}
	}
}
