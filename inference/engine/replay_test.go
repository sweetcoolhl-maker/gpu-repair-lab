package main

import (
	"math"
	"testing"
)

func equal(t *testing.T, got, want float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > eps {
		t.Fatalf("got %v want %v", got, want)
	}
}

func fixture() (Config, Trace, []Episode) {
	c := Config{policy: "react", slow: 1, regular: 1, borrow: 1, batch: 1, overhead: .1, baseReserve: 48, kvBW: 12, hostKV: 1, release: .2}
	x := Ticket{id: 1, gpus: 8, arrival: 100, grant: 100.35, end: 101.35, ahead: 1}
	y := Ticket{id: 2, gpus: 16, arrival: 101.35, grant: 101.35, end: 102.35}
	g := Episode{lo: 99, hi: 105, offers: []Ticket{x}, stream: []Invocation{{100, 10, 15}, {100, 10, 12}}}
	return c, Trace{tickets: []Ticket{x, y}}, []Episode{g}
}
func TestAtomicStepAndDownstreamDelay(t *testing.T) {
	c, tr, e := fixture()
	s := replay(tr, e, c, &Model{})
	equal(t, s.loanBusy, .4)
	equal(t, s.inside, .35)
	equal(t, s.occupied, .6)
	equal(t, s.occupiedInGap, .35)
	equal(t, s.delay, .25*24)
	equal(t, s.baseBusy, 2.3)
	if s.interrupted != 1 || s.replayed != 13 || s.affected != 2 || s.misses != 1 || s.n != 2 || s.finished != 0 {
		t.Fatal(s)
	}
}
func TestTransferBothDirectionsAndHostFallback(t *testing.T) {
	c, tr, e := fixture()
	c.migrate = true
	s := replay(tr, e, c, &Model{})
	size := 16. / 8192.
	equal(t, s.kvOut, size)
	equal(t, s.hostPeak, size)
	equal(t, s.delay, (.35+size/12)*24)
	equal(t, s.baseBusy, 2.3+.1+size/12)
	if s.replayed != 0 {
		t.Fatal(s)
	}
	c.hostKV = 0
	s = replay(tr, e, c, &Model{})
	if s.replayed != 13 || s.kvOut != 0 {
		t.Fatal(s)
	}
}
func TestDrainWaitsForInFlightTokens(t *testing.T) {
	c, tr, e := fixture()
	c.policy = "drain"
	s := replay(tr, e, c, &Model{})
	equal(t, s.delay, (1.2+.2-.35)*24)
	if s.finished != 1 || s.tokens != 12 || s.interrupted != 0 {
		t.Fatal(s)
	}
}
func TestMemoryAndIdentity(t *testing.T) {
	c, tr, e := fixture()
	c.batch = 8
	for _, r := range []struct {
		held float64
		n    int
	}{{48, 8}, {59, 2}, {60, 1}, {61, 0}, {80, 0}} {
		c.baseReserve = r.held
		if c.seats() != r.n {
			t.Fatal(r)
		}
	}
	equal(t, kvSize(8191), 1)
	equal(t, kvSize(17), 32./8192)
	s := replay(tr, e, c, &Model{})
	c.policy = "off"
	b := replay(tr, e, c, &Model{})
	equal(t, s.baseBusy, b.baseBusy)
	equal(t, s.delay, 0)
	if s.active > 0 || s.kvOut > 0 {
		t.Fatal(s)
	}
}
func TestObservedHistoryUsesEndedPausesOnly(t *testing.T) {
	var tr Trace
	for i := 1; i <= 13; i++ {
		tr.tickets = append(tr.tickets, Ticket{id: i, ahead: 1, arrival: 0, grant: float64(i)})
	}
	tr.tickets = append(tr.tickets, Ticket{id: 15, ahead: 1, arrival: 12.5, grant: 20})
	h := observedHistory(tr)
	equal(t, h[15], 8)
	equal(t, h[2], 0)
}
func TestInformationBoundary(t *testing.T) {
	c, _, _ := fixture()
	r := Ticket{arrival: 10, ahead: 2, mean: 24, floor: 20, elapsed: 2, grant: 40, gpus: 8}
	for _, k := range []string{"react", "guard", "floor", "age", "budget", "budget8", "lend", "mean", "history", "guard_history", "demand"} {
		c.policy = k
		a, b, ok := contract(r, 12, c)
		x := r
		x.grant = 11
		d, e, ok2 := contract(x, 12, c)
		if a != d || b != e || ok != ok2 {
			t.Fatal(k)
		}
	}
	c.policy = "budget8"
	r.gpus = 16
	if _, _, ok := contract(r, 12, c); ok {
		t.Fatal("wide group admitted")
	}
	c.policy = "lend"
	a, b, ok := contract(r, 12, c)
	equal(t, a, 12)
	equal(t, b, 16.88)
	if !ok {
		t.Fatal("history not used")
	}
}
func TestLongAtomicPromptIsRejectedBeforeLaunch(t *testing.T) {
	c, tr, e := fixture()
	c.policy = "guard"
	c.expected = .2
	tr.tickets[0].grant = 100.62
	e[0].offers[0].grant = 100.62
	e[0].offers[0].floor = .62
	e[0].stream[1].prompt = 20
	m := &Model{}
	m.prefill[20] = .4
	s := replay(tr, e, c, m)
	equal(t, s.loanBusy, 0)
	equal(t, s.delay, 0)
	c.policy = "floor"
	v := replay(tr, e, c, m)
	equal(t, v.loanBusy, .5)
	if v.delay <= 0 {
		t.Fatal(v)
	}
}
func TestContinuousAdmission(t *testing.T) {
	c, tr, e := fixture()
	c.batch = 2
	c.policy = "off"
	e[0].stream = []Invocation{{100, 10, 50}, {100.1, 10, 2}}
	s := replay(tr, e, c, &Model{})
	if s.time[1] >= s.time[0] {
		t.Fatal("short job should join a running batch")
	}
	equal(t, s.baseBusy, 5.1)
}
func TestSkipActivationAndDemandGate(t *testing.T) {
	c, tr, e := fixture()
	e[0].stream = nil
	c.policy = "demand"
	e[0].offers[0].floor = 3
	s := replay(tr, e, c, &Model{})
	if s.active != 0 || s.delay > eps {
		t.Fatal(s)
	}
	c.policy = "react"
	c.activate = 1
	v := replay(tr, e, c, &Model{})
	equal(t, v.loanBusy, 0)
	equal(t, v.delay, .85*24)
}
func TestCurveAndOriginalClock(t *testing.T) {
	v := curve([]Point{{10, 2}, {2, 1}})
	equal(t, v[1], 1)
	equal(t, v[6], 1.5)
	equal(t, v[100], 2)
	_, tr, _ := fixture()
	stream := []Invocation{{0, 10, 2}, {10, 10, 3}}
	e := episodes(tr, stream, 1, 12, 5)
	if len(e) != 1 || len(e[0].stream) != 2 {
		t.Fatal(e)
	}
	equal(t, e[0].lo, 88)
	equal(t, e[0].hi, 105.35)
}
