// Place the requested return at time zero. Both devices are already hot.
// All counters here are recomputed from logical arrivals around that instant.
package main

import (
	"encoding/csv"
	"math"
	"os"
	"strings"
)

type Plan struct {
	label           string
	mode            Mode
	estimate, pause float64
}

func controls() []Plan {
	out := []Plan{}
	for _, m := range modes {
		switch m.name {
		case "rebuild", "restart", "retry500", "copy", "congested", "drain2", "drain10", "fail":
			out = append(out, Plan{label: m.name, mode: m})
		}
	}
	for _, c := range []struct {
		name            string
		nominal, actual float64
	}{
		{"cap_fast", 10, 10}, {"cap_slow", .63, .63}, {"cap_shift", 10, .63},
	} {
		out = append(out, Plan{c.name, Mode{name: c.name, retry: .05, bandwidth: c.actual}, c.nominal, 0})
	}
	for _, p := range []struct {
		tag  string
		lead float64
	}{{"250ms", .25}, {"500ms", .5}, {"2s", 2}} {
		if p.lead < 2 {
			out = append(out, Plan{label: "drain_" + p.tag, mode: Mode{retry: .05}, pause: p.lead})
		}
		out = append(out, Plan{"hybrid_" + p.tag, Mode{retry: .05, bandwidth: 10}, 10, p.lead})
	}
	out = append(out, Plan{"hybrid_shift", Mode{retry: .05, bandwidth: .63}, 10, 2})
	for _, stress := range []struct {
		name             string
		estimate, actual float64
	}{
		{"half_shift", 10, .63}, {"half_slow", .63, .63}, {"half_90pct", 10, 9}, {"half_margin", 8, 9},
	} {
		out = append(out, Plan{stress.name, Mode{retry: .05, bandwidth: stress.actual}, stress.estimate, .5})
	}
	return out
}

func (p Plan) choice() AllowTransfer {
	if p.estimate == 0 {
		return nil
	}
	return func(inflight, gib float64) bool { return inflight+gib/p.estimate <= .100 }
}

func starved(gaps []float64, speed, cap float64) float64 {
	credit, stall := 0., 0.
	for _, g := range gaps {
		credit += 1/speed - g
		if credit < 0 {
			stall -= credit
			credit = 0
		}
		credit = math.Min(credit, cap)
	}
	return stall
}

func cohort(work []Req, start, end float64) []string {
	attempts, completed, good, tokens, affected, stalled, qualified, capOK, maxOK, slowOK, fastOK := 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
	first, waiting := 0., 0.
	for i := range work {
		r := &work[i]
		if r.arrival < start || r.arrival >= end {
			continue
		}
		attempts++
		if r.withdrawn {
			affected++
		}
		if r.failed {
			continue
		}
		if r.output != r.delivered || len(r.intervals)+1 != r.delivered {
			panic("incomplete output")
		}
		completed++
		tokens += r.delivered
		first += r.first - r.arrival
		w := starved(r.intervals, 10, math.Inf(1))
		waiting += w
		if w > .100000001 {
			stalled++
		}
		if r.first-r.arrival > 2 || r.last-r.first > .05*float64(r.output-1) {
			continue
		}
		good++
		if r.gap <= .25 {
			maxOK++
		}
		if w <= .100000001 {
			qualified++
		}
		if starved(r.intervals, 10, 2) <= .100000001 {
			capOK++
		}
		if starved(r.intervals, 5, math.Inf(1)) <= .100000001 {
			slowOK++
		}
		if starved(r.intervals, 20, math.Inf(1)) <= .100000001 {
			fastOK++
		}
	}
	return fields(attempts, completed, tokens, affected, good, maxOK, qualified, capOK, slowOK, fastOK, stalled, first, waiting)
}

func main() {
	m := profile(os.Args[1])
	w := csv.NewWriter(os.Stdout)
	check(w.Write(strings.Fields("workload rate grid phase recall policy lag_s over100ms kv_gib rebuilt duplicates begin end arrivals completed tokens affected good gap_ok qualified capped slow fast stalled first_s wait_s")))
	for _, name := range []string{"conv", "code"} {
		src := traffic(os.Args[1], name)
		for _, rate := range []float64{.125, .25, .5, 1, 2} {
			for point := 0; point < 32; point++ {
				input := stream(src, rate, float64(point)/32)
				for i, r := range input {
					if r.arrival >= 360 {
						input = input[:i]
						break
					}
				}
				for _, recall := range []int{1, 0} {
					for _, plan := range controls() {
						if recall == 0 && plan.label != "rebuild" && plan.label != "drain2" && plan.label != "drain10" && !strings.HasPrefix(plan.label, "drain_") {
							continue
						}
						s, work := serveWith(input, 1, 6*(1-recall), 1-recall, plan.mode, m, true, 1, plan.choice(), plan.pause)
						late := 0
						if s.lag > .1 {
							late = 1
						}
						for _, bounds := range [][2]float64{{-30, 60}, {-60, 300}} {
							a, b := bounds[0], bounds[1]
							row := fields(name, rate, point%2, point/2, recall, plan.label, s.lag, late, s.kv, s.recomputed, s.duplicates, a, b)
							check(w.Write(append(row, cohort(work, a, b)...)))
						}
					}
				}
			}
		}
	}
	w.Flush()
	check(w.Error())
}
