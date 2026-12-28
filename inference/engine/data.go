// Recovery-gap inference replay. All times are seconds and memory is GiB.
package main

import (
	"encoding/csv"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
)

const eps = 1e-7
const limit = 8192
const maxBatch = 16
const kvPerGB = 8192 // 32 layers, 8 KV heads, 128 dimensions, BF16 keys and values.
const modelGB = 15.0
const engineGB = 4.0
const capacityGB = 80.0

func check(err error) {
	if err != nil {
		panic(err)
	}
}
func read(dir, name string) [][]string {
	f, e := os.Open(filepath.Join(dir, name+".csv"))
	check(e)
	defer f.Close()
	rows, e := csv.NewReader(f).ReadAll()
	check(e)
	return rows[1:]
}
func num(s string) float64   { v, e := strconv.ParseFloat(s, 64); check(e); return v }
func integer(s string) int   { v, e := strconv.Atoi(s); check(e); return v }
func fixed(v float64) string { return strconv.FormatFloat(v, 'f', 7, 64) }
func fields(vals ...interface{}) []string {
	r := []string{}
	for _, x := range vals {
		switch v := x.(type) {
		case float64:
			r = append(r, fixed(v))
		default:
			r = append(r, fmt.Sprint(v))
		}
	}
	return r
}

type Point struct {
	x int
	y float64
}
type Times [limit + 1]float64
type Model struct {
	prefill Times
	decode  [maxBatch + 1]Times
}

func curve(pts []Point) Times {
	if len(pts) < 2 {
		panic("missing curve")
	}
	sort.Slice(pts, func(i, j int) bool { return pts[i].x < pts[j].x })
	var out Times
	for i, k := 0, 0; i <= limit; i++ {
		for k < len(pts)-1 && pts[k+1].x <= i {
			k++
		}
		left := pts[k]
		out[i] = left.y
		if i > left.x && k < len(pts)-1 {
			right := pts[k+1]
			out[i] += (right.y - left.y) * float64(i-left.x) / float64(right.x-left.x)
		}
	}
	return out
}
func profile(dir string) *Model {
	var m Model
	var dense, prompt []Point
	var decode [maxBatch + 1][]Point
	for _, r := range read(dir, "timing") {
		v := Point{integer(r[2]), num(r[3]) / 1000}
		switch r[0] {
		case "dense":
			dense = append(dense, v)
		case "prompt":
			prompt = append(prompt, v)
		case "decode":
			b := integer(r[1])
			decode[b] = append(decode[b], v)
		}
	}
	a, p := curve(dense), curve(prompt)
	for i := 1; i <= limit; i++ {
		m.prefill[i] = a[i] + p[i]
	}
	for b := 1; b <= maxBatch; b++ {
		d := curve(decode[b])
		for i := 0; i <= limit; i++ {
			m.decode[b][i] = a[(b+7)/8*8] + d[i]
		}
	}
	return &m
}

type Invocation struct {
	arrival        float64
	prompt, output int
}

func traffic(dir, name string) []Invocation {
	var trace []Invocation
	for _, v := range read(dir, name) {
		trace = append(trace, Invocation{num(v[0]), integer(v[1]), integer(v[2])})
	}
	return trace
}

type Ticket struct {
	trial                                     int
	id, gpus, ahead, rank                     int
	arrival, mean, floor, grant, end, elapsed float64
}
type Trace struct {
	seed    int
	tickets []Ticket
}

func readTraces(dir, name string) []Trace {
	var out []Trace
	for _, r := range read(dir, name) {
		seed := integer(r[0])
		if len(out) == 0 || out[len(out)-1].seed != seed {
			out = append(out, Trace{seed: seed})
		}
		tr := &out[len(out)-1]
		tr.tickets = append(tr.tickets, Ticket{0, integer(r[1]), integer(r[3]), integer(r[5]), integer(r[4]),
			num(r[2]), num(r[7]), num(r[8]), num(r[9]), num(r[10]), num(r[6])})
	}
	for _, tr := range out {
		k := 0
		for i, r := range tr.tickets {
			if r.ahead > 0 {
				tr.tickets[i].trial = k
				k++
			}
		}
		sort.Slice(tr.tickets, func(i, j int) bool { return tr.tickets[i].rank < tr.tickets[j].rank })
	}
	return out
}

type Episode struct {
	lo, hi float64
	offers []Ticket
	stream []Invocation
}

func episodes(tr Trace, trace []Invocation, rate, before, after float64) []Episode {
	var e []Episode
	period := trace[len(trace)-1].arrival + 1.
	rng := rand.New(rand.NewSource(int64(tr.seed)))
	shift := rng.Float64() * period
	offers := []Ticket{}
	for _, r := range tr.tickets {
		if r.ahead > 0 {
			offers = append(offers, r)
		}
	}
	sort.SliceStable(offers, func(i, j int) bool { return offers[i].arrival < offers[j].arrival })
	for _, r := range offers {
		if len(e) == 0 || r.arrival-before > e[len(e)-1].hi {
			e = append(e, Episode{lo: r.arrival - before, hi: r.grant + after})
		}
		g := &e[len(e)-1]
		g.offers = append(g.offers, r)
		g.hi = math.Max(g.hi, r.grant+after)
	}
	for i := range e {
		g := &e[i]
		phase := math.Mod(g.lo*rate+shift, period)
		idx := sort.Search(len(trace), func(i int) bool { return trace[i].arrival >= phase })
		for j := idx; j < idx+len(trace); j++ {
			x := trace[j%len(trace)]
			x.arrival = g.lo + (x.arrival+period*float64(j/len(trace))-phase)/rate
			if x.arrival >= g.hi {
				break
			}
			g.stream = append(g.stream, x)
		}
	}
	return e
}
