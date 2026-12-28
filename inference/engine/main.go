package main

import (
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

func scenarios() []Config {
	// Separate costs: stage/wake, then reclaim and make the device runnable.
	baseline := Config{store: "flare", mode: "host", activate: 1.3, release: 1, expected: 1,
		baseReserve: 48, kvBW: 12, hostKV: 16, rate: 1, slow: 1, overhead: .0005,
		regular: 3, batch: 8, borrow: 1}
	cases := []Config{baseline}
	for _, key := range []string{"resident", "longer", "combo", "combo_busy", "breach", "token", "steady", "first", "recurring", "padded", "heldout", "extra", "tight", "daos", "aistore", "quarter", "hot", "cold", "slow_exit", "unexpected", "scarce", "no_fit", "light", "busy", "all", "small_batch", "fast_kv", "no_host", "slow_model", "faster_restore", "copy_pressure"} {
		c := baseline
		c.mode = key
		switch key {
		case "resident":
			c.activate = 0
			c.release = .001
			c.expected = .001
		case "breach":
			c.release = 7
		case "combo", "combo_busy":
			c.store = "heldout"
			if key == "combo_busy" {
				c.regular = 2
			}
		case "padded":
			c.expected = 5.3
		case "extra":
			c.regular = 6
		case "tight":
			c.regular = 2
		case "heldout", "daos", "aistore", "quarter":
			c.store = key
		case "hot":
			c.activate = .35
			c.release = .25
			c.expected = .25
		case "cold":
			c.activate = 20
		case "slow_exit":
			c.release = 5
			c.expected = 5
		case "unexpected":
			c.release = 5
		case "scarce":
			c.baseReserve = 59
		case "no_fit":
			c.baseReserve = 61
		case "light":
			c.rate = .4
		case "busy":
			c.rate = 1.6
		case "all":
			c.borrow = 128
		case "small_batch":
			c.batch = 2
		case "fast_kv":
			c.kvBW = 48
		case "no_host":
			c.hostKV = 0
		case "slow_model":
			c.slow = 2
		case "faster_restore": // Storage gets faster than the advertised read estimates.
		case "copy_pressure":
			c.link = 1
		}
		cases = append(cases, c)
	}
	return cases
}

func compare(s, b Score) (int, int, int, int, int) {
	if s.n != b.n {
		panic("different traffic")
	}
	worse, faster, lag, gained, lost := 0, 0, 0, 0, 0
	for i, t := range s.time {
		if t > b.time[i]+.1 {
			lag++
		}
		if s.slo[i] && !b.slo[i] {
			gained++
		}
		if b.slo[i] && !s.slo[i] {
			lost++
		}
		if t > b.time[i]+eps {
			worse++
		}
		if t < b.time[i]-eps {
			faster++
		}
	}
	return worse, faster, lag, gained, lost
}

var header = "store mode load seed policy gaps gross_s headroom_s seats borrowers replicas busy_s inside_s empty_gaps gap_busy_p50 gap_busy_p95 occupied_s occupied_inside_s activation_s cleanup_s done tokens interrupted replay_tokens peak_kv_gib sent_gib peak_host_gib requests within_slo p99_ttft p99_max_gap p99_e2e base_busy_s saved_s misses affected worst_late_s delay_gpu_s net_gpu_s full_cost_net_s delta_slo worse faster worse_100ms gained lost training_gpu_s"

func metrics(c Config, seed int, name string, s, b Score) []string {
	worse, faster, lag, gained, lost := compare(s, b)
	saved := b.baseBusy - s.baseBusy
	return fields(c.store, c.mode, c.load, seed, name, s.offers, s.gross, s.headroom, c.seats(), s.borrowers, s.active, s.loanBusy, s.inside, s.empty, s.typical, s.high, s.occupied, s.occupiedInGap, s.activation, s.teardown,
		s.finished, s.tokens, s.interrupted, s.replayed, s.peakKV, s.kvOut, s.hostPeak, s.n, s.met, s.tailTTFT, s.tailGap, s.tailEnd,
		s.baseBusy, saved, s.misses, s.affected, s.maxLate, s.delay, saved-s.delay, saved-s.delay-s.occupiedInGap, s.met-b.met, worse, faster, lag, gained, lost, s.baseCost)
}

func simulate(c Config, t Trace, traffic []Invocation, model *Model) [][]string {
	var output [][]string
	if c.mode == "faster_restore" {
		t.tickets = append([]Ticket(nil), t.tickets...)
		for i := range t.tickets {
			t.tickets[i].floor *= 1.35
			t.tickets[i].mean *= 1.35
		}
	}
	before, after := 12., 5.
	if c.mode == "longer" {
		before, after = 60, 30
	}
	groups := episodes(t, traffic, c.rate, before, after)
	c.policy = "off"
	c.migrate = false
	base := replay(t, groups, c, model)
	output = append(output, metrics(c, t.seed, "off", base, base))

	for _, policy := range []string{"react", "drain", "fixed5", "fixed10", "fixed20", "history", "lend", "mean", "floor", "pressure", "age", "guard", "guard_history", "guard_mean", "demand", "guard_oracle", "oracle", "budget", "budget_age", "budget8"} {
		c.policy = policy
		for _, c.migrate = range []bool{false, true} {
			if policy == "drain" && c.migrate {
				continue
			}
			if c.mode != "host" {
				switch policy {
				case "budget", "budget_age", "budget8", "react", "floor", "guard", "age", "guard_history", "lend", "demand", "guard_oracle":
				default:
					continue
				}
			}
			arm := policy
			if c.migrate {
				arm += "_kv"
			}
			v := replay(t, groups, c, model)
			if math.IsNaN(v.baseBusy) {
				panic("invalid work")
			}
			output = append(output, metrics(c, t.seed, arm, v, base))

		}
	}
	return output
}

func main() {
	if len(os.Args) != 3 {
		panic("expected input directory and output CSV")
	}
	dir := os.Args[1]
	f, err := os.Create(os.Args[2])
	check(err)
	w := csv.NewWriter(f)
	check(w.Write(strings.Fields(header)))
	model := profile(dir)
	stores := map[string][]Trace{}
	for _, name := range []string{"flare", "aistore", "daos", "quarter", "heldout"} {
		stores[name] = readTraces(dir, name)
	}
	type task struct {
		cfg     Config
		trace   Trace
		traffic []Invocation
	}
	var jobs []task
	for _, name := range []string{"conv", "code"} {
		arr := traffic(dir, name)
		for _, c := range scenarios() {
			c.load = name
			for _, t := range stores[c.store] {
				jobs = append(jobs, task{c, t, arr})
			}
		}
	}
	results := make([][][]string, len(jobs))
	queue := make(chan int)
	var wg sync.WaitGroup
	for k := 0; k < 4; k++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range queue {
				j := jobs[i]
				results[i] = simulate(j.cfg, j.trace, j.traffic, model)
			}
		}()
	}
	for i := range jobs {
		queue <- i
	}
	close(queue)
	wg.Wait()
	rows := 0
	for _, set := range results {
		for _, row := range set {
			check(w.Write(row))
			rows++
		}
	}
	w.Flush()
	check(w.Error())
	check(f.Close())
	fmt.Printf("wrote %d paired policy rows to %s\n", rows, filepath.Base(os.Args[2]))
}
