// SPDX-License-Identifier: Apache-2.0
package plugin

import (
	"fmt"
	"math/rand"
	"os"
	"sort"
	"testing"
	"time"
)

// Replay only the intersection. Retain original card IDs; never repack.
func matchPair(hs []host, q []demand) (snapshot, snapshot) {
	a, b := populate(hs, q, 90, "pack"), populate(hs, q, 90, "first")
	check(len(a.places) == len(b.places))
	for _, s := range []*snapshot{&a, &b} {
		s.hs = append([]host(nil), hs...)
		s.accepted = 0
		for i, j := range s.places {
			if a.places[i] < 0 || b.places[i] < 0 {
				s.places[i] = -1
				continue
			}
			s.hs[j].restore(q[i], s.mask[i])
			s.accepted += q[i].gpu()
		}
	}
	check(a.accepted == b.accepted)
	return a, b
}

type ticket struct {
	d  demand
	a  home
	id int
}

// Plan locally, without committing. If FIFO leaves a returning owner behind,
// discard the tentative plan and pin owners before backfilling the remaining space.
func wavePlan(nodes []host, lo int, waiting []ticket, policy string) ([]ticket, bool) {
	hs := append([]host(nil), nodes...)
	todo := append([]ticket(nil), waiting...)
	due := func(j ticket) bool { return j.a.host >= lo && j.a.host < lo+len(hs) }
	if policy == "typed" || policy == "reserve-type" || policy == "reserve-size" {
		sort.SliceStable(todo, func(i, j int) bool {
			a, b := todo[i].d, todo[j].d
			if policy != "reserve-size" && (a.spec == "") != (b.spec == "") {
				return a.spec != ""
			}
			return a.gpu() > b.gpu()
		})
	}
	if policy == "reserve-size" || policy == "reserve-type" || policy == "home" || policy == "hybrid" || policy == "affinity" {
		next := todo[:0]
		for _, j := range todo {
			if !due(j) {
				next = append(next, j)
				continue
			}
			h := &hs[j.a.host-lo]
			if policy == "affinity" {
				k := h.fit(j.d)
				if k < 0 {
					next = append(next, j)
				} else {
					h.take(j.d, k)
				}
			} else {
				h.restore(j.d, j.a.mask)
			}
		}
		todo = next
	}
	if policy == "home" {
		return todo, false
	}
	next := todo[:0]
	for _, j := range todo {
		c := pick(hs, j.d, "pack", nil, &metrics{}, nil, nil)
		if c.node < 0 {
			if policy == "retry" && due(j) {
				fallback, _ := wavePlan(nodes, lo, waiting, "hybrid")
				return fallback, true
			}
			next = append(next, j)
		} else {
			hs[c.node].take(j.d, c.card)
		}
	}
	return next, false
}

func TestChallenge(t *testing.T) {
	if os.Getenv("CHALLENGE") == "" {
		t.Skip()
	}
	base, pods, _ := inputs("gpuspec33")
	out, e := os.Create(os.Getenv("CHALLENGE"))
	if e != nil {
		t.Fatal(e)
	}
	defer out.Close()
	fmt.Fprintln(out, "seed,layout,waves,rep,method,packed,demand,initial,final,sum,retries,ns")
	for seed := 301; seed <= 324; seed++ {
		r := rand.New(rand.NewSource(int64(seed)))
		hs := append([]host(nil), base...)
		q := append([]demand(nil), pods...)
		r.Shuffle(len(q), func(i, j int) { q[i], q[j] = q[j], q[i] })
		r.Shuffle(len(hs), func(i, j int) { hs[i], hs[j] = hs[j], hs[i] })
		a, b := matchPair(hs, q)
		if os.Getenv("INDEPENDENT") == "1" {
			a, b = populate(hs, q, 90, "pack"), populate(hs, q, 90, "first")
		}
		for k, s := range []snapshot{a, b} {
			layout := []string{"pack", "first"}[k]
			nodes, ds, returns, owners := outage(s, hs, q, "tenth", int64(seed))
			plan := solve(nodes, ds, "pack", nil, false).plan
			todo := []ticket{}
			demanded, left := 0, 0
			for i, j := range plan {
				demanded += ds[i].gpu()
				if j < 0 {
					todo = append(todo, ticket{ds[i], owners[i], i})
					left += ds[i].gpu()
				}
			}
			for _, steps := range []int{1, 8, 32} {
				methods := []string{"fifo", "typed", "home", "affinity", "hybrid", "retry"}
				r.Shuffle(len(methods), func(i, j int) { methods[i], methods[j] = methods[j], methods[i] })
				for rep := 0; rep < 2; rep++ {
					if rep == 1 {
						reverse(methods)
					}
					for _, method := range methods {
						start := time.Now()
						rest := todo
						sum, rem, retries := left, left, 0
						for w := 1; w <= steps; w++ {
							lo, hi := (w-1)*len(returns)/steps, w*len(returns)/steps
							var rolled bool
							rest, rolled = wavePlan(returns[lo:hi], lo, rest, method)
							if rolled {
								retries++
							}
							rem = 0
							for _, j := range rest {
								if method == "home" || method == "hybrid" || method == "retry" {
									check(j.a.host >= hi)
								}
								rem += j.d.gpu()
							}
							sum += rem
						}
						elapsed := time.Since(start).Nanoseconds()
						if steps == 8 && (method == "fifo" || method == "home" || method == "hybrid") {
							ref := method
							if ref == "fifo" {
								ref = "delta"
							}
							baseline := recoverBatch(nodes, returns, ds, owners, plan, ref)
							check(sum == baseline.sum && rem == baseline.curve[8])
						}
						fmt.Fprintf(out, "%d,%s,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d\n", seed, layout, steps, rep, method, s.accepted, demanded, left, rem, sum, retries, elapsed)
					}
				}
			}
		}
	}
}

// Two 1-GPU devices. Packing 400+400 together strands a later 600.
// Feasible original card map: (400+600,400+600).
func TestCardCertificate(t *testing.T) {
	h := small("T4", 1000)
	h.cards = 2
	h.slots[1] = 1000
	h.free = 2000
	var q []ticket
	for i, m := range []int{400, 400, 600, 600} {
		q = append(q, ticket{demand{1, 1, 1, m, "T4"}, home{0, 1 << (i % 2)}, i})
	}
	for _, name := range []string{"fifo", "affinity", "hybrid", "retry"} {
		rest, rollback := wavePlan([]host{h}, 0, q, name)
		if name == "fifo" || name == "affinity" {
			check(len(rest) == 1)
		} else {
			check(len(rest) == 0)
		}
		check(rollback == (name == "retry"))
	}
}

// No return rank is used for sorting. Only membership in this wave matters.
func TestValidation(t *testing.T) {
	if os.Getenv("VALIDATE") == "" {
		t.Skip()
	}
	base, pods, _ := inputs("gpuspec33")
	out, e := os.Create(os.Getenv("VALIDATE"))
	if e != nil {
		t.Fatal(e)
	}
	defer out.Close()
	fmt.Fprintln(out, "seed,layout,order,rep,method,initial,jobs,final,post_milli,post_jobs,ns")
	for seed := 401; seed <= 432; seed++ {
		r := rand.New(rand.NewSource(int64(seed)))
		hs := append([]host(nil), base...)
		q := append([]demand(nil), pods...)
		r.Shuffle(len(q), func(i, j int) { q[i], q[j] = q[j], q[i] })
		r.Shuffle(len(hs), func(i, j int) { hs[i], hs[j] = hs[j], hs[i] })
		for _, layout := range []string{"pack", "first"} {
			nodes, ds, returns, owners := outage(populate(hs, q, 90, layout), hs, q, "tenth", int64(seed))
			plan := solve(nodes, ds, "pack", nil, false).plan
			for _, order := range []string{"forward", "reverse"} {
				if order == "reverse" {
					for i, j := 0, len(returns)-1; i < j; i, j = i+1, j-1 {
						returns[i], returns[j] = returns[j], returns[i]
					}
					for i := range owners {
						owners[i].host = len(returns) - 1 - owners[i].host
					}
				}
				var todo []ticket
				left := 0
				for i, j := range plan {
					if j < 0 {
						todo = append(todo, ticket{ds[i], owners[i], i})
						left += ds[i].gpu()
					}
				}
				methods := []string{"fifo", "typed", "hybrid", "reserve-type", "reserve-size"}
				r.Shuffle(len(methods), func(i, j int) { methods[i], methods[j] = methods[j], methods[i] })
				for rep := 0; rep < 2; rep++ {
					if rep == 1 {
						reverse(methods)
					}
					for _, method := range methods {
						start := time.Now()
						rest := todo
						area, jobs, rem := 0, 0, 0
						for w := 1; w <= 8; w++ {
							lo, hi := (w-1)*len(returns)/8, w*len(returns)/8
							rest, _ = wavePlan(returns[lo:hi], lo, rest, method)
							jobs += len(rest)
							rem = 0
							for _, j := range rest {
								rem += j.d.gpu()
								if method != "fifo" && method != "typed" {
									check(j.a.host >= hi)
								}
							}
							area += rem
						}
						elapsed := time.Since(start).Nanoseconds()
						fmt.Fprintf(out, "%d,%s,%s,%d,%s,%d,%d,%d,%d,%d,%d\n", seed, layout, order, rep, method, left, len(todo), rem, area, jobs, elapsed)
					}
				}
			}
		}
	}
}
