package main

import (
	"math"
	"testing"
)

func TestExpiryHasOneOwner(t *testing.T) {
	if len(changes(1, 6, 1)) != 0 {
		t.Fatal("renewal forced a cold start")
	}
	got := changes(1, 2, 1)
	if len(got) != 2 || got[0] != (Change{600, false}) || got[1] != (Change{1800, true}) {
		t.Fatal(got)
	}
	if admitAt(-1, 2) != 0 || admitAt(1799, 2) != 1800 || admitAt(1797, 2) != 1797 || admitAt(1801, 2) != 1801 {
		t.Fatal("drain window")
	}
}

func TestCopyChargesInFlightAndBothTransfers(t *testing.T) {
	w := Worker{active: true, ready: 10.25}
	for i := 0; i < 2; i++ {
		w.live = append(w.live, &Req{Invocation: Invocation{2, 4095, 9}, done: 2})
	}
	var s Stats
	var q []Rescue
	evacuate(&w, 10, Mode{retry: .125, bandwidth: 1}, &s, &q)
	if w.active || len(w.live) != 0 || s.kv != 1 || s.lag != 1.25 || len(q) != 2 || q[0].ready != 10.875 || q[1].ready != 11.375 {
		t.Fatal(s, q)
	}
	if q[0].r == q[1].r || !q[0].r.copied {
		t.Fatal("lost ownership")
	}
}

func TestSuppressDuplicates(t *testing.T) {
	r := Req{Invocation: Invocation{0, 20, 4}}
	r.emit(0, .01, 2, true)
	var s Stats
	var q []Rescue
	evacuate(&Worker{active: true, live: []*Req{&r}}, .02, Mode{restart: true}, &s, &q)
	r.emit(.5, .01, 1, true)
	r.emit(.51, .01, 3, true)
	s.account(&r)
	if s.tokens != 4 || s.duplicates != 2 || len(r.intervals) != 3 || r.first != .01 || math.Abs(r.gap-.51) > 1e-9 || s.stall != 1 {
		t.Fatal(s, r)
	}
}

func TestBoundaryAndLogicalCompletions(t *testing.T) {
	// Concurrent prompts occupy both workers. One worker leaves at 300.
	var model Model
	model.prefill[1] = .02
	src := []Invocation{{299.99, 1, 5}, {299.99, 1, 5}}
	for _, c := range modes {
		s, rows := serve(src, 1, 1, 0, c, &model, true, 1)
		if s.recalls != 1 || s.completed+s.drop != 2 || s.tokens != 5*s.completed || s.lag < .01 {
			t.Fatal(c, s)
		}
		if c.fail {
			if s.retried != 0 || s.drop != 1 {
				t.Fatal(c, s)
			}
		} else if s.retried != 1 || s.recovered != 1 || len(rows[1].intervals) != 4 {
			t.Fatal(c, s)
		}
	}
}

func TestNewWorkerWaitsAndDeadlineIncludesQueue(t *testing.T) {
	var m Model
	m.prefill[1] = 11
	s, _ := serve([]Invocation{{0, 1, 1}, {0, 1, 1}}, 0, 6, 1, Mode{start: 15}, &m, false, 1)
	if s.queueFail != 1 || s.good != 0 || s.completed != 1 {
		t.Fatal(s)
	}
}

func TestDrainDoesNotUseNextGrant(t *testing.T) {
	var m Model
	m.prefill[1] = .25
	src := []Invocation{{1799.99, 1, 3}, {1799.99, 1, 3}}
	for _, next := range []int{0, 1} {
		s, rows := serve(src, 1, 6, next, Mode{name: "drain2"}, &m, false, 1)
		if s.recalls != 0 || rows[1].first < 1800.25 {
			t.Fatal(s, rows)
		}
	}
}

func TestSharePermanentCapacity(t *testing.T) {
	var m Model
	m.prefill[1] = .1
	s, _ := serve([]Invocation{{1, 1, 1}, {1, 1, 1}}, 0, 0, 0, Mode{}, &m, false, 2)
	if s.completed != 2 || s.good != 2 || s.recalls != 0 {
		t.Fatal(s)
	}
}
