// SPDX-License-Identifier: Apache-2.0
// Copied into the upstream plugin package by reproduce.py to call native scorers.
package plugin

import (
	"encoding/csv"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	st "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type"
	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/utils"
)

type host struct {
	cpu, cap, mem, free, cards int
	slots                      [8]int
	model                      string
}
type demand struct {
	cpu, mem, n, m int
	spec           string
}

func (d demand) gpu() int { return d.n * d.m }
func (d demand) native() st.PodResource {
	return st.PodResource{MilliCpu: int64(d.cpu), MilliGpu: int64(d.m), GpuNumber: d.n, GpuType: d.spec}
}
func (h host) native() st.NodeResource {
	r := st.NodeResource{MilliCpuLeft: int64(h.cpu), MilliCpuCapacity: int64(h.cap), GpuNumber: h.cards, GpuType: h.model, MilliGpuLeftList: make([]int64, h.cards)}
	for i := range r.MilliGpuLeftList {
		r.MilliGpuLeftList[i] = int64(h.slots[i])
	}
	return r
}
func check(ok bool) {
	if !ok {
		panic("invariant violated")
	}
}
func number(s string) int {
	v, e := strconv.Atoi(s)
	if e != nil {
		panic(e)
	}
	return v
}
func rows(key string) [][]string {
	f, e := os.Open(filepath.Join(os.Getenv("OPENB"), "openb_"+key+".csv"))
	if e != nil {
		panic(e)
	}
	defer f.Close()
	data, e := csv.NewReader(f).ReadAll()
	if e != nil {
		panic(e)
	}
	return data[1:]
}
func inputs(trace string) (hs []host, ds []demand, profile st.TargetPodList) {
	for _, r := range rows("node_list_gpu_node") {
		k := number(r[3])
		check(k > 0 && k <= 8)
		h := host{cpu: number(r[1]), cap: number(r[1]), mem: number(r[2]), free: k * 1000, cards: k, model: r[4]}
		for i := 0; i < k; i++ {
			h.slots[i] = 1000
		}
		hs = append(hs, h)
	}
	counts := map[st.PodResource]float64{}
	for _, r := range rows("pod_list_" + trace) {
		d := demand{number(r[1]), number(r[2]), number(r[3]), number(r[4]), r[5]}
		if d.n == 0 {
			continue
		}
		check(d.n > 0 && d.m > 0 && d.m <= 1000 && (d.n == 1 || d.m == 1000))
		ds = append(ds, d)
		counts[d.native()]++
	}
	// Give FGD the full trace's most common shapes. No runtime labels.
	all := utils.SortTargetPodInDecreasingCount(counts)
	sum := 0.0
	for _, a := range all {
		profile = append(profile, a)
		sum += a.Percentage
		if sum >= 0.60*float64(len(ds)) {
			break
		}
	}
	for i := range profile {
		profile[i].Percentage /= sum
	}
	check(len(ds) == 7064 && len(hs) == 1213)
	return
}

// Tightest legal card. Multiple GPU requests always require whole devices.
func (h *host) fit(d demand) int {
	if h.cpu < d.cpu || h.mem < d.mem || h.free < d.gpu() {
		return -1
	}
	if d.spec != "" && d.spec != h.model && !strings.Contains("|"+d.spec+"|", "|"+h.model+"|") {
		return -1
	}
	k, left := -1, d.n
	for i := 0; i < h.cards; i++ {
		if h.slots[i] < d.m {
			continue
		}
		if k < 0 || h.slots[i] < h.slots[k] {
			k = i
		}
		left--
		if left <= 0 && h.slots[k] == d.m {
			return k
		}
	}
	if left > 0 {
		return -1
	}
	return k
}
func (h *host) take(d demand, k int) {
	check(k >= 0 && k < h.cards && h.slots[k] >= d.m && h.cpu >= d.cpu && h.mem >= d.mem)
	h.cpu -= d.cpu
	h.mem -= d.mem
	h.free -= d.gpu()
	h.slots[k] -= d.m
	left := d.n - 1
	for i := 0; left > 0 && i < h.cards; i++ {
		if h.slots[i] == 1000 {
			h.slots[i] = 0
			left--
		}
	}
	check(left == 0 && h.free >= 0)
}

type shape struct {
	d       demand
	pending int
	live    int
	cursor  int
	xor     int // XOR of tracked IDs; only decoded for a singleton
}
type index struct {
	groups      []shape
	ids         []int
	watch, sole [][]int
	limit       int
	probes      int
}

func newIndex(hs []host, q []demand, limit int) *index {
	x := &index{limit: limit, watch: make([][]int, len(hs)), sole: make([][]int, len(hs))}
	keys := map[demand]int{}
	for _, d := range q {
		id, ok := keys[d]
		if !ok {
			id = len(x.groups)
			keys[d] = id
			x.groups = append(x.groups, shape{d: d})
		}
		x.ids = append(x.ids, id)
		x.groups[id].pending++
	}
	for i := range x.groups {
		x.refill(i, hs)
	}
	return x
}

// A rejected host cannot become feasible again in a shrink-only epoch.
// Two distinct witnesses certify that a one-host commit cannot kill the last option.
func (x *index) refill(i int, hs []host) {
	g := &x.groups[i]
	for g.live < x.limit && g.cursor < len(hs) {
		j := g.cursor
		g.cursor++
		x.probes++
		if hs[j].fit(g.d) < 0 {
			continue
		}
		g.live++
		g.xor ^= j
		x.watch[j] = append(x.watch[j], i)
	}
	if g.live == 1 {
		x.sole[g.xor] = append(x.sole[g.xor], i)
	}
}
func (x *index) changed(j int, hs []host) {
	kept := x.watch[j][:0]
	for _, i := range x.watch[j] {
		g := &x.groups[i]
		if g.pending == 0 {
			continue
		}
		x.probes++
		if hs[j].fit(g.d) >= 0 {
			kept = append(kept, i)
			continue
		}
		g.live--
		g.xor ^= j
		x.refill(i, hs)
	}
	x.watch[j] = kept
}
func (x *index) loss(j int, after host) int {
	loss := 0
	for _, i := range x.sole[j] {
		g := &x.groups[i]
		if g.pending > 0 && g.live == 1 {
			x.probes++
			if after.fit(g.d) < 0 {
				loss += g.pending
			}
		}
	}
	return loss
}

type choice struct{ node, card, loss, score, space, slot int }

func (c choice) better(b choice) bool {
	if b.node < 0 {
		return true
	}
	if c.loss != b.loss {
		return c.loss < b.loss
	}
	if c.score != b.score {
		return c.score > b.score
	}
	if c.space != b.space {
		return c.space < b.space
	}
	return c.slot < b.slot
}

type scoreKey struct {
	h host
	d demand
}
type rating struct{ s, k int }
type metrics struct {
	scan, extra, restored, milli, typed, blocked, skipped, comparisons int
	active                                                             []int
	plan                                                               []int
	elapsed                                                            int64
}

// Failed shapes form an antichain under componentwise fit implication.
func covers(a, b demand) bool {
	if a.cpu > b.cpu || a.mem > b.mem || a.n > b.n || a.m > b.m {
		return false
	}
	if a.spec == "" || a.spec == b.spec {
		return true
	}
	if b.spec == "" {
		return false
	}
	for _, v := range strings.Split(b.spec, "|") {
		if !strings.Contains("|"+a.spec+"|", "|"+v+"|") {
			return false
		}
	}
	return true
}

// A fractional, type-compatible flow relaxation. Enumerate all GPU model cuts.
// Also discard individually impossible requests before building the cut.
func upper(hs []host, q []demand) (int, int) {
	ids := map[string]int{}
	for _, h := range hs {
		if _, ok := ids[h.model]; !ok {
			ids[h.model] = 1 << len(ids)
		}
	}
	n := 1 << len(ids)
	balance := make([]int, n)
	for _, h := range hs {
		balance[ids[h.model]] -= h.free
	}
	viable := 0
	for _, d := range q {
		mask := 0
		for j, h := range hs {
			if hs[j].fit(d) >= 0 {
				mask |= ids[h.model]
			}
		}
		if mask != 0 {
			balance[mask] += d.gpu()
			viable += d.gpu()
		}
	}
	// Subset sums of restricted demand less capacity inside each cut.
	for bit := 1; bit < n; bit *= 2 {
		for m := 0; m < n; m++ {
			if m&bit != 0 {
				balance[m] += balance[m^bit]
			}
		}
	}
	short := 0
	for _, v := range balance {
		if v > short {
			short = v
		}
	}
	return viable, viable - short
}

func pick(hs []host, d demand, policy string, x *index, m *metrics, profile st.TargetPodList, memo map[scoreKey]rating) choice {
	best := choice{node: -1}
	count := len(hs)
	if m.active != nil {
		count = len(m.active)
	}
	for pos := 0; pos < count; pos++ {
		j := pos
		if m.active != nil {
			j = m.active[pos]
		}
		h := &hs[j]
		m.scan++
		k := h.fit(d)
		if k < 0 {
			continue
		}
		c := choice{node: j, card: k, space: h.free, slot: h.slots[k]}
		switch policy {
		case "first":
			return c
		case "best":
			c.score = int(getBestFitScore(h.native(), d.native()))
		case "fgd":
			key := scoreKey{*h, d}
			v, ok := memo[key]
			if !ok {
				s, id := calculateGpuShareFragExtendScore(h.native(), d.native(), &profile)
				if d.m < 1000 {
					k = number(id)
				}
				v = rating{int(s), k}
				memo[key] = v
			}
			c.score = v.s
			c.card = v.k
			c.slot = h.slots[v.k]
		}
		if x != nil && len(x.sole[j]) > 0 {
			after := *h
			after.take(d, c.card)
			c.loss = x.loss(j, after)
		}
		if c.better(best) {
			best = c
		}
	}
	return best
}
func solve(initial []host, batch []demand, policy string, profile st.TargetPodList, diagnose bool) metrics {
	hs := append([]host(nil), initial...)
	q := append([]demand(nil), batch...)
	m := metrics{plan: make([]int, len(q))}
	start := time.Now()
	if policy == "typed" {
		sort.SliceStable(q, func(i, j int) bool {
			if (q[i].spec == "") != (q[j].spec == "") {
				return q[i].spec != ""
			}
			return q[i].gpu() > q[j].gpu()
		})
	}
	if policy == "active" || policy == "exact" || policy == "frontier" {
		m.active = make([]int, 0, len(hs))
		for j := range hs {
			if hs[j].free > 0 {
				m.active = append(m.active, j)
			}
		}
	}
	failed := map[demand]bool{}
	var frontier []demand
	var x *index
	if policy == "watch" || policy == "eager" || policy == "large-watch" {
		if policy == "large-watch" {
			sort.SliceStable(q, func(i, j int) bool { return q[i].gpu() > q[j].gpu() })
		}
		limit := 2
		if policy == "eager" {
			limit = len(hs)
		}
		x = newIndex(hs, q, limit)
	}
	if policy == "large" {
		sort.SliceStable(q, func(i, j int) bool { return q[i].gpu() > q[j].gpu() })
	}
	if policy == "scarce" {
		count := map[demand]int{}
		for _, d := range q {
			if _, ok := count[d]; !ok {
				n := 0
				for j := range hs {
					m.extra++
					if hs[j].fit(d) >= 0 {
						n++
					}
				}
				count[d] = n
			}
		}
		sort.SliceStable(q, func(i, j int) bool { return count[q[i]] < count[q[j]] })
	}
	memo := map[scoreKey]rating{}
	for i, d := range q {
		if x != nil {
			x.groups[x.ids[i]].pending--
		}
		m.plan[i] = -1
		if policy == "exact" && failed[d] {
			m.skipped++
			continue
		}
		if policy == "frontier" {
			skip := false
			for _, a := range frontier {
				m.comparisons++
				if covers(a, d) {
					skip = true
					break
				}
			}
			if skip {
				m.skipped++
				continue
			}
		}
		c := pick(hs, d, policy, x, &m, profile, memo)
		if c.node < 0 {
			if policy == "exact" {
				failed[d] = true
			}
			if policy == "frontier" {
				kept := frontier[:0]
				for _, a := range frontier {
					m.comparisons++
					if !covers(d, a) {
						kept = append(kept, a)
					}
				}
				frontier = append(kept, d)
			}
			continue
		}
		m.plan[i] = c.node*8 + c.card
		hs[c.node].take(d, c.card)
		if m.active != nil && hs[c.node].free == 0 {
			j := sort.SearchInts(m.active, c.node)
			check(j < len(m.active) && m.active[j] == c.node)
			m.active = append(m.active[:j], m.active[j+1:]...)
		}
		if x != nil {
			x.changed(c.node, hs)
		}
		m.restored++
		m.milli += d.gpu()
		if d.spec != "" {
			m.typed++
		}
	}
	m.elapsed = time.Since(start).Nanoseconds()
	if x != nil {
		m.extra = x.probes
	}
	if !diagnose {
		return m
	}
	// Count rejected requests that individually fit at the start of the epoch.
	// This diagnostic isn't available to the scheduler and is outside timing.
	for i, d := range q {
		if m.plan[i] < 0 {
			for j := range initial {
				if initial[j].fit(d) >= 0 {
					m.blocked++
					break
				}
			}
		}
	}
	return m
}

type snapshot struct {
	hs                []host
	places, mask      []int
	offered, accepted int
}

func populate(base []host, ds []demand, pct int, layout string) snapshot {
	s := snapshot{hs: append([]host(nil), base...)}
	total := 0
	for _, h := range base {
		total += h.free
	}
	for _, d := range ds {
		c := pick(s.hs, d, layout, nil, &metrics{}, nil, nil)
		s.places = append(s.places, c.node)
		mask := 0
		if c.node >= 0 {
			before := s.hs[c.node]
			after := before
			after.take(d, c.card)
			for a := range before.slots {
				if before.slots[a] != after.slots[a] {
					mask |= 1 << a
				}
			}
		}
		s.mask = append(s.mask, mask)
		s.offered += d.gpu()
		if c.node >= 0 {
			s.hs[c.node].take(d, c.card)
			s.accepted += d.gpu()
		}
		if s.offered*100 >= total*pct {
			break
		}
	}
	return s
}
func outage(s snapshot, base []host, ds []demand, kind string, seed int64) (hs []host, q []demand, returns []host, owners []home) {
	perm := rand.New(rand.NewSource(seed + 10000)).Perm(len(s.hs))
	dead := map[int]bool{}
	limit := len(perm) / 10
	if kind == "quarter" {
		limit = len(perm) / 4
	}
	if kind == "T4" {
		limit = 0
		for _, h := range s.hs {
			if h.model == "T4" {
				limit++
			}
		}
		limit /= 2
	}
	for _, i := range perm {
		if len(dead) == limit {
			break
		}
		if kind != "T4" || s.hs[i].model == "T4" {
			dead[i] = true
		}
	}
	where := map[int]int{}
	for _, j := range perm {
		if dead[j] {
			where[j] = len(returns)
			returns = append(returns, base[j])
		}
	}
	for j, h := range s.hs {
		if !dead[j] {
			hs = append(hs, h)
		}
	}
	for i, j := range s.places {
		if dead[j] {
			q = append(q, ds[i])
			owners = append(owners, home{where[j], s.mask[i]})
		}
	}
	return
}
func TestPanel(t *testing.T) {
	root := os.Getenv("OPENB")
	if root == "" {
		t.Skip()
	}
	first, last := number(os.Getenv("FIRST")), number(os.Getenv("LAST"))
	out, e := os.Create(os.Getenv("OUT"))
	if e != nil {
		t.Fatal(e)
	}
	defer out.Close()
	waves, e := os.Create(os.Getenv("OUT") + ".waves")
	if e != nil {
		t.Fatal(e)
	}
	defer waves.Close()
	fmt.Fprintln(waves, "trace,seed,layout,load,fault,rep,policy,jobs,demand,initial,final,unserved_sum,ns,scan,curve")
	fmt.Fprintln(out, "trace,seed,layout,load,fault,rep,policy,offered,packed,jobs,demand,typed,restored,milli,typed_ok,lost,scan,extra,ns,skipped,comparisons,viable,upper")
	for _, trace := range []string{"default", "gpuspec33"} {
		base, pods, profile := inputs(trace)
		for seed := first; seed <= last; seed++ {
			layout := "pack"
			if seed >= 201 {
				layout = "first"
			}
			hs := append([]host(nil), base...)
			ds := append([]demand(nil), pods...)
			r := rand.New(rand.NewSource(int64(seed)))
			r.Shuffle(len(ds), func(i, j int) { ds[i], ds[j] = ds[j], ds[i] })
			r.Shuffle(len(hs), func(i, j int) { hs[i], hs[j] = hs[j], hs[i] })
			for _, pct := range []int{75, 90} {
				s := populate(hs, ds, pct, layout)
				for _, kind := range []string{"tenth", "quarter", "T4"} {
					nodes, q, returns, owners := outage(s, hs, ds, kind, int64(seed))
					amount, typed := 0, 0
					for _, d := range q {
						amount += d.gpu()
						if d.spec != "" {
							typed++
						}
					}
					viable, bound := upper(nodes, q)
					policies := []string{"active", "exact", "frontier", "typed", "first", "pack", "best", "fgd", "large", "scarce", "watch", "eager", "large-watch"}
					r.Shuffle(len(policies), func(i, j int) { policies[i], policies[j] = policies[j], policies[i] })
					for rep := 0; rep < 2; rep++ {
						if rep == 1 {
							reverse(policies)
						}
						var ref, packed []int
						for _, policy := range policies {
							m := solve(nodes, q, policy, profile, true)
							check(m.milli <= bound)
							if policy == "pack" || m.active != nil {
								if packed != nil {
									for i, k := range packed {
										check(k == m.plan[i])
									}
								}
								packed = m.plan
							}
							if policy == "watch" || policy == "eager" {
								if ref != nil {
									for i, k := range ref {
										check(k == m.plan[i])
									}
								}
								ref = m.plan
							}
							fmt.Fprintf(out, "%s,%d,%s,%d,%s,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", trace, seed, layout, pct, kind, rep, policy, s.offered, s.accepted, len(q), amount, typed, m.restored, m.milli, m.typed, m.blocked, m.scan, m.extra, m.elapsed, m.skipped, m.comparisons, viable, bound)
						}
						if rep == 0 {
							wavePanel(waves, fmt.Sprintf("%s,%d,%s,%d,%s", trace, seed, layout, pct, kind), nodes, returns, q, owners, packed, amount, r)
						}
					}
				}
			}
			t.Log(trace, seed, len(profile))
		}
	}
}

type home struct{ host, mask int }

func reverse(s []string) {
	for i, j := 0, len(s)-1; i < j; i, j = i+1, j-1 {
		s[i], s[j] = s[j], s[i]
	}
}

// Replay the exact physical card set. Re-running best-fit could invalidate the certificate.
func (h *host) restore(d demand, mask int) {
	check(h.fit(d) >= 0)
	count := 0
	for k := 0; k < h.cards; k++ {
		if mask&(1<<k) != 0 {
			check(h.slots[k] >= d.m)
			h.slots[k] -= d.m
			count++
		}
	}
	check(count == d.n)
	h.free -= d.gpu()
	h.cpu -= d.cpu
	h.mem -= d.mem
}

type recovery struct {
	plan       []int
	curve      []int
	scans, sum int
	ns         int64
}

func recoverBatch(nodes, returns []host, q []demand, owners []home, packed []int, method string) recovery {
	hs := append([]host(nil), nodes...)
	todo := []int{}
	result := recovery{plan: make([]int, len(q))}
	left := 0
	for i, p := range packed {
		if p < 0 {
			todo = append(todo, i)
			left += q[i].gpu()
		} else {
			hs[p/8].take(q[i], p%8)
		}
	}
	result.curve = []int{left}
	result.sum = left
	start := time.Now()
	for wave := 1; wave <= 8; wave++ {
		lo, hi := (wave-1)*len(returns)/8, wave*len(returns)/8
		offset := len(hs)
		hs = append(hs, returns[lo:hi]...)
		if method == "home" || method == "hybrid" {
			pending := todo[:0]
			for _, i := range todo {
				a := owners[i]
				if a.host >= lo && a.host < hi {
					hs[len(nodes)+a.host].restore(q[i], a.mask)
					left -= q[i].gpu()
					result.plan[i] = -wave
				} else {
					pending = append(pending, i)
				}
			}
			todo = pending
		}
		if method != "home" && method != "stale" && len(todo) > 0 {
			if method == "full" {
				offset = 0
			}
			policy := "pack"
			if method == "active" || method == "exact" || method == "frontier" {
				policy = method
			}
			batch := make([]demand, len(todo))
			for k, i := range todo {
				batch[k] = q[i]
			}
			m := solve(hs[offset:], batch, policy, nil, false)
			result.scans += m.scan
			pending := todo[:0]
			for k, i := range todo {
				p := m.plan[k]
				if p < 0 {
					pending = append(pending, i)
					continue
				}
				j := offset + p/8
				hs[j].take(q[i], p%8)
				left -= q[i].gpu()
				result.plan[i] = wave*100000 + j*8 + p%8
			}
			todo = pending
		}
		check(left >= 0)
		result.curve = append(result.curve, left)
		result.sum += left
	}
	result.ns = time.Since(start).Nanoseconds()
	if method == "hybrid" || method == "home" {
		check(left == 0 && len(todo) == 0)
	}
	return result
}
func wavePanel(out *os.File, key string, nodes, returns []host, q []demand, owners []home, packed []int, amount int, r *rand.Rand) {
	methods := []string{"full", "delta", "active", "exact", "frontier", "stale", "home", "hybrid"}
	r.Shuffle(len(methods), func(i, j int) { methods[i], methods[j] = methods[j], methods[i] })
	var ref []int
	for rep := 0; rep < 2; rep++ {
		if rep == 1 {
			reverse(methods)
		}
		for _, method := range methods {
			result := recoverBatch(nodes, returns, q, owners, packed, method)
			if method != "home" && method != "hybrid" && method != "stale" {
				if ref != nil {
					for j, v := range ref {
						check(v == result.plan[j])
					}
				}
				ref = result.plan
			}
			fmt.Fprintf(out, "%s,%d,%s,%d,%d,%d,%d,%d,%d,%d,%v\n", key, rep, method, len(q), amount, result.curve[0], result.curve[8], result.sum, result.ns, result.scans, result.curve)
		}
	}
}
