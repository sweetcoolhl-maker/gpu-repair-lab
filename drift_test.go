// SPDX-License-Identifier: Apache-2.0
package plugin

import (
	"encoding/csv"
	"fmt"
	"math/bits"
	"math/rand"
	"os"
	"reflect"
	"sort"
	"testing"
)

// Device identities are synthetic. A set bit in changed means a new UUID.
// Each scenario starts from an immutable snapshot; no production fencing is implied.
type returned struct {
	h       host
	changed int
	down    bool
}

func (r returned) oldFits(j ticket) bool {
	mask := j.a.mask
	if r.down || mask&r.changed != 0 || mask>>r.h.cards != 0 || bits.OnesCount(uint(mask)) != j.d.n || r.h.fit(j.d) < 0 {
		return false
	}
	for k := 0; k < r.h.cards; k++ {
		if mask&(1<<k) != 0 && r.h.slots[k] < j.d.m {
			return false
		}
	}
	return true
}
func (r *returned) apply(j ticket, exact bool) bool {
	if r.down {
		return false
	}
	if exact && r.oldFits(j) {
		r.h.restore(j.d, j.a.mask)
		return true
	}
	k := r.h.fit(j.d)
	if k < 0 {
		return false
	}
	r.h.take(j.d, k)
	return true
}
func restoreOwners(r returned, q []ticket, method string) (returned, []ticket, int) {
	// Sorting only affects owner assignment. Keep backfill in original displacement order.
	order := append([]ticket(nil), q...)
	if method != "host" && method != "card" {
		sort.SliceStable(order, func(i, j int) bool { return order[i].d.gpu() > order[j].d.gpu() })
	}
	trial := r
	if method == "atomic" {
		for _, j := range order {
			if !trial.oldFits(j) {
				return restoreOwners(r, q, "bfd")
			}
			trial.h.restore(j.d, j.a.mask)
		}
		return trial, nil, len(order)
	}
	var left []ticket
	hits := 0
	for _, j := range order {
		exact := (method == "card" || method == "card-bfd") && r.oldFits(j)
		if exact {
			hits++
		}
		if !r.apply(j, exact) {
			left = append(left, j)
		}
	}
	return r, left, hits
}
func mutate(base []host, kind string, seed int64, focus *home) ([]returned, int, int) {
	rng := rand.New(rand.NewSource(seed + 77777))
	out := make([]returned, len(base))
	outside, changed := 0, 0
	for i, h := range base {
		r := returned{h: h}
		target, other, coin := rng.Intn(4) == 0, rng.Intn(4) == 0, rng.Intn(h.cards)
		if focus != nil {
			// Small outages: deliberately touch a card of the first pending owner.
			target = i == focus.host
			other = target
			if target {
				coin = bits.TrailingZeros(uint(focus.mask))
			}
		}
		if target {
			switch kind {
			case "uuid":
				r.changed = 1 << coin
			case "sku", "both":
				r.h.model = "T4"
				if h.model == "T4" {
					r.h.model = "P100"
				}
				r.changed = (1 << h.cards) - 1
			case "quarantine":
				r.down = true
			}
		}
		if other && (kind == "busy" || kind == "both") {
			// One full-card external tenant, consuming CPU and main memory too.
			d := demand{4000, 8192, 1, 1000, ""}
			check(r.h.fit(d) >= 0)
			r.h.take(d, coin)
			outside++
		}
		if r.changed != 0 || r.down {
			changed++
		}
		out[i] = r
	}
	return out, outside, changed
}

type replayResult struct{ final, area, local, exact, late, wait int }

func replayDrift(snapshot []returned, q []ticket, method string) replayResult {
	hosts := append([]returned(nil), snapshot...)
	rest := append([]ticket(nil), q...)
	var z replayResult
	for w := 1; w <= 8; w++ {
		lo, hi := (w-1)*len(hosts)/8, w*len(hosts)/8
		due := make([][]ticket, hi-lo)
		var pending []ticket
		for _, j := range rest {
			if j.a.host >= lo && j.a.host < hi {
				due[j.a.host-lo] = append(due[j.a.host-lo], j)
			} else {
				pending = append(pending, j)
			}
		}
		for k, js := range due {
			r, left, hits := restoreOwners(hosts[k+lo], js, method)
			z.exact += hits
			hosts[k+lo] = r
			pending = append(pending, left...)
			for _, j := range js {
				z.local += j.d.gpu()
			}
			for _, j := range left {
				z.local -= j.d.gpu()
			}
		}
		sort.Slice(pending, func(i, j int) bool { return pending[i].id < pending[j].id })
		// Earlier hosts cannot regain capacity. All policies scan the same new wave.
		hs := make([]host, hi-lo)
		for i, r := range hosts[lo:hi] {
			if !r.down {
				hs[i] = r.h
			}
		}
		rest = nil
		z.final = 0
		for _, j := range pending {
			c := pick(hs, j.d, "pack", nil, &metrics{}, nil, nil)
			if c.node < 0 {
				rest = append(rest, j)
				z.final += j.d.gpu()
				continue
			}
			hs[c.node].take(j.d, c.card)
			if c.node+lo == j.a.host {
				z.local += j.d.gpu()
			}
		}
		z.area += z.final
		z.wait += len(rest)
	}
	z.late = len(rest)
	return z
}

func TestDriftSafety(t *testing.T) {
	h := small("T4", 1000)
	h.cards = 2
	h.free = 2000
	h.slots[1] = 1000
	makeTask := func(m, mask int) ticket { return ticket{demand{1, 1, 1, m, "T4"}, home{0, mask}, 0} }
	q := []ticket{makeTask(600, 1), makeTask(500, 2), makeTask(300, 2), makeTask(200, 1), makeTask(200, 1), makeTask(200, 2)}
	_, left, _ := restoreOwners(returned{h: h}, q, "bfd")
	check(len(left) == 1)
	_, left, _ = restoreOwners(returned{h: h}, q, "atomic")
	check(len(left) == 0)
	h.take(demand{1, 1, 1, 400, ""}, 1)
	// A valid old 600 can strand a 1000 under individual FIFO replay.
	q = []ticket{makeTask(600, 1), makeTask(1000, 2)}
	_, left, _ = restoreOwners(returned{h: h}, q, "card")
	check(len(left) == 1)
	_, left, _ = restoreOwners(returned{h: h}, q, "atomic")
	check(len(left) == 0)
	for _, r := range []returned{{h: h, down: true}, {h: h, changed: 1}} {
		check(!r.oldFits(q[0]))
		_, left, hits := restoreOwners(r, q, "atomic")
		check(hits == 0 && (r.down == (len(left) == 2)))
	}
	bad := h
	bad.model = "P100"
	check(!(returned{h: bad}).oldFits(q[0]))
	// BFD can also be damaged by pinning an individually feasible large old owner.
	h2 := small("T4", 1000)
	h2.cards = 2
	h2.slots[1] = 800
	h2.free = 1800
	q = []ticket{makeTask(800, 1), makeTask(600, 2), makeTask(400, 2)}
	_, left, _ = restoreOwners(returned{h: h2}, q, "card-bfd")
	check(len(left) == 1)
	_, left, _ = restoreOwners(returned{h: h2}, q, "atomic")
	check(len(left) == 0)
}

func TestDrift(t *testing.T) {
	path := os.Getenv("DRIFT")
	if path == "" {
		t.Skip()
	}
	f, e := os.Create(path)
	if e != nil {
		t.Fatal(e)
	}
	defer f.Close()
	out := csv.NewWriter(f)
	write := func(s ...interface{}) {
		var fields []string
		for _, v := range s {
			fields = append(fields, fmt.Sprint(v))
		}
		if e := out.Write(fields); e != nil {
			t.Fatal(e)
		}
	}
	write("trace", "layout", "seed", "event", "method", "changed", "occupied", "displaced", "initial", "jobs", "final", "area", "local", "exact", "late", "wait")
	for _, trace := range []string{"gpuspec33", "default"} {
		base, pods, _ := inputs(trace)
		for _, start := range []int{401, 501} {
			if start == 401 && trace != "gpuspec33" {
				continue
			}
			for seed := start; seed < start+32; seed++ {
				r := rand.New(rand.NewSource(int64(seed)))
				hs := append([]host(nil), base...)
				q := append([]demand(nil), pods...)
				r.Shuffle(len(q), func(i, j int) { q[i], q[j] = q[j], q[i] })
				r.Shuffle(len(hs), func(i, j int) { hs[i], hs[j] = hs[j], hs[i] })
				for _, layout := range []string{"first", "pack"} {
					placed := populate(hs, q, 90, layout)
					if start == 501 {
						for _, count := range []int{1, 3} {
							missing := rand.New(rand.NewSource(int64(seed + 10000))).Perm(len(hs))[:count]
							homeID := map[int]int{}
							var back, alive []host
							for k, j := range missing {
								homeID[j] = k
								back = append(back, hs[j])
							}
							for j, h := range placed.hs {
								if _, ok := homeID[j]; !ok {
									alive = append(alive, h)
								}
							}
							var jobs []demand
							var who []home
							for i, j := range placed.places {
								if k, ok := homeID[j]; ok {
									jobs = append(jobs, q[i])
									who = append(who, home{k, placed.mask[i]})
								}
							}
							var todo []ticket
							total, left := 0, 0
							for i, j := range solve(alive, jobs, "pack", nil, false).plan {
								total += jobs[i].gpu()
								if j < 0 {
									left += jobs[i].gpu()
									todo = append(todo, ticket{jobs[i], who[i], i})
								}
							}
							for _, event := range []string{"clean", "uuid", "sku", "busy", "both", "quarantine"} {
								var focus *home
								if len(todo) > 0 {
									focus = &todo[0].a
								}
								snap, busy, changed := mutate(back, event, int64(seed), focus)
								if focus != nil && event != "clean" {
									check(busy+changed > 0)
								}
								for _, method := range []string{"host", "card", "bfd", "card-bfd", "atomic"} {
									z := replayDrift(snap, todo, method)
									write(trace, layout, seed, fmt.Sprint(count, "-", event), method, changed, busy, total, left, len(todo), z.final, z.area, z.local, z.exact, z.late, z.wait)
								}
							}
						}
					}
					nodes, ds, returns, owners := outage(placed, hs, q, "tenth", int64(seed))
					plan := solve(nodes, ds, "pack", nil, false).plan
					for _, order := range []string{"forward", "reverse"} {
						if order == "reverse" {
							if start == 501 {
								continue
							}
							for i, j := 0, len(returns)-1; i < j; i, j = i+1, j-1 {
								returns[i], returns[j] = returns[j], returns[i]
							}
							for i := range owners {
								owners[i].host = len(returns) - 1 - owners[i].host
							}
						}
						var todo []ticket
						left, total := 0, 0
						for i, j := range plan {
							total += ds[i].gpu()
							if j < 0 {
								todo = append(todo, ticket{ds[i], owners[i], i})
								left += ds[i].gpu()
							}
						}
						events := []string{"clean", "uuid", "sku", "busy", "both", "quarantine"}
						if start == 401 {
							events = []string{order}
						}
						for _, event := range events {
							snap, busy, changed := mutate(returns, event, int64(seed), nil)
							for _, method := range []string{"host", "card", "bfd", "card-bfd", "atomic"} {
								z := replayDrift(snap, todo, method)
								check(z.local+z.final <= left && z.final <= left && z.area <= 8*left)
								if start == 401 && (method == "host" || method == "card") {
									old := "affinity"
									if method == "card" {
										old = "hybrid"
									}
									rest := todo
									area := 0
									for w := 1; w <= 8; w++ {
										lo, hi := (w-1)*len(returns)/8, w*len(returns)/8
										rest, _ = wavePlan(returns[lo:hi], lo, rest, old)
										for _, j := range rest {
											area += j.d.gpu()
										}
									}
									check(z.area == area && z.late == len(rest))
								}
								write(trace, layout, seed, event, method, changed, busy, total, left, len(todo), z.final, z.area, z.local, z.exact, z.late, z.wait)
							}
							if !reflect.DeepEqual(snap, func() []returned { x, _, _ := mutate(returns, event, int64(seed), nil); return x }()) {
								t.Fatal("snapshot mutation")
							}
						}
					}
				}
			}
		}
	}
	out.Flush()
	if out.Error() != nil {
		t.Fatal(out.Error())
	}
}

// Single-writer model of the commit boundary, not a distributed lock.
// Node recreation, inventory, allocation and readiness changes advance epoch.
// Duplicate delivery of the same immutable plan ID must not spend twice.
type versionedHost struct {
	returned
	epoch   uint64
	applied map[string]bool
}

func (r *versionedHost) commit(planID string, expected uint64, jobs []ticket) bool {
	if r.applied[planID] {
		return true
	}
	if r.epoch != expected || r.down {
		return false
	}
	draft := r.returned
	for _, j := range jobs {
		if !draft.oldFits(j) {
			return false
		}
		draft.h.restore(j.d, j.a.mask)
	}
	r.applied[planID] = true
	r.returned = draft
	r.epoch++
	return true
}
func TestDriftFence(t *testing.T) {
	h := small("T4", 1000)
	node := versionedHost{returned{h: h}, 1, map[string]bool{}}
	task := ticket{demand{1, 1, 1, 600, "T4"}, home{0, 1}, 1}
	second := task
	second.id = 2
	check(!node.commit("partial", 1, []ticket{task, second}) && node.h == h)
	node.changed = 1
	node.epoch++
	check(!node.commit("old", 1, []ticket{task}))
	check(!node.commit("wrong-id", 2, []ticket{task}))
	// The controller explicitly revalidates the new card for the new generation.
	node.changed = 0
	node.epoch++
	node.h.take(demand{1, 1, 1, 300, ""}, 0)
	node.epoch++
	check(!node.commit("late", 3, []ticket{task}))
	check(node.commit("new", 4, []ticket{task}))
	check(node.commit("new", 4, []ticket{task}) && node.h.free == 100 && node.epoch == 5)
	check(!node.commit("other", 4, []ticket{second}))
}
