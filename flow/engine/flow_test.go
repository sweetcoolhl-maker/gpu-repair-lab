package main

import (
	"math"
	"testing"
)

func TestLagBudget(t *testing.T) {
	for _, c := range []struct {
		estimate, actual, lag float64
		copied                bool
	}{
		{10, 10, .09, true}, {8, 10, .04, false}, {10, 5, .14, true},
	} {
		p := Plan{mode: Mode{bandwidth: c.actual}, estimate: c.estimate}
		r := &Req{Invocation: Invocation{-1, 4096, 10}, done: 1}
		w := Worker{live: []*Req{r}, active: true, ready: .04}
		var s Stats
		var q []Rescue
		evacuateWith(&w, 0, p.mode, &s, &q, p.choice())
		if math.Abs(s.lag-c.lag) > 1e-8 || r.copied != c.copied || len(q) != 1 || !r.withdrawn || w.active {
			t.Fatal(c, r, s)
		}
	}
}

func TestOrderAndCap(t *testing.T) {
	a := []float64{.32, .01, .01, .01, .01, .01, .01, .01, .01}
	b := []float64{.01, .01, .01, .01, .01, .01, .01, .01, .32}
	if math.Abs(starved(a, 10, 2)-.22) > 1e-8 || starved(b, 10, 2) != 0 || starved(b, 10, .1) == 0 {
		t.Fatal("gap order or cap ignored")
	}
}

func TestFalseNoticeDoesNotRelease(t *testing.T) {
	var m Model
	m.prefill[4] = .3
	src := []Invocation{{-.1, 4, 2}, {-.1, 4, 2}}
	for _, actual := range []int{0, 1} {
		s, a := serveWith(src, 1, 6*(1-actual), 1-actual, Mode{}, &m, true, 1, nil, .5)
		if s.lag != 0 || a[1].first < .3 || a[1].withdrawn {
			t.Fatal(s, a)
		}
	}
}

func TestRebuildVersusCopy(t *testing.T) {
	var m Model
	m.prefill[4] = .02
	src := []Invocation{{-.01, 4, 7}, {-.01, 4, 7}}
	for _, allowed := range []bool{false, true} {
		calls := 0
		f := func(residual, size float64) bool {
			calls++
			if math.Abs(residual-.0105) > 1e-9 || size != 16./8192. {
				t.Fatal(residual, size)
			}
			return allowed
		}
		s, rows := serveWith(src, 1, 0, 0, Mode{bandwidth: 1}, &m, true, 1, f, 0)
		if calls != 1 || !rows[1].withdrawn || rows[1].delivered != 7 || len(rows[1].intervals) != 6 || allowed != (s.kv > 0) || allowed == (s.recomputed > 0) {
			t.Fatal(s, rows)
		}
	}
}
