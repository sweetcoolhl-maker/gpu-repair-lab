package main

import (
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

func main() {
	if len(os.Args) != 3 {
		panic("supply inference and temporary directory")
	}
	dir := os.Args[2]
	m := profile(os.Args[1])
	f, e := os.Create(filepath.Join(dir, "paths.csv"))
	check(e)
	defer f.Close()
	w := csv.NewWriter(f)
	defer w.Flush()
	check(w.Write(strings.Fields("trace rate phase mode prev length next offered complete tokens good strict smooth single good_single ttft_bad tpot_bad gap_bad queue_fail drop interrupted retried recovered good_retry replay_tokens duplicate_tokens kv_gib return_lag")))
	var lock sync.Mutex
	var jobs sync.WaitGroup
	sem := make(chan struct{}, 4)
	for _, trace := range []string{"conv", "code"} {
		for _, rate := range []float64{.125, .25, .5, 1., 2.} {
			for phase := 0; phase < 4; phase++ {
				jobs.Add(1)
				sem <- struct{}{}
				go func(name string, rate float64, p int) {
					defer jobs.Done()
					defer func() { <-sem }()
					arrivals := stream(traffic(os.Args[1], name), rate, float64(p)/4)
					for _, c := range modes {
						base, input := 1, arrivals
						if c.name == "pooled" {
							base = 2
							input = append(append([]Invocation{}, arrivals...), stream(traffic(os.Args[1], name), rate, math.Mod(float64(p)/4+.375, 1))...)
							sort.SliceStable(input, func(i, j int) bool { return input[i].arrival < input[j].arrival })
						}
						for a := 0; a < 2; a++ {
							for l := 0; l <= 6; l++ {
								for b := 0; b < 2; b++ {
									sample := name == "conv" && rate == 1 && p == 0 && a == 1 && l == 3 && b == 0 && (c.name == "copy" || c.name == "rebuild" || c.name == "fail")
									s, requests := serve(input, a, l, b, c, m, sample, base)
									if sample {
										writeDetail(filepath.Join(dir, c.name+".csv"), requests)
									}
									r := append(fields(name, rate, p, c.name, a, l, b), row(s)...)
									lock.Lock()
									check(w.Write(r))
									lock.Unlock()
								}
							}
						}
					}
				}(trace, rate, phase)
			}
		}
	}
	jobs.Wait()
	w.Flush()
	check(w.Error())
	fmt.Println("all serving paths complete")
}
