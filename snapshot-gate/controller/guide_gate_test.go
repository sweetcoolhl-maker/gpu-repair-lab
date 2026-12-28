// Install under agent/internal/controller of the pinned Snapshot repository.
package controller

import (
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ai-dynamo/snapshot/agent/internal/lifecyclehooks"
	api "github.com/ai-dynamo/snapshot/api/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/yaml"
)

var guideStart = time.Unix(1735689600, 0).UTC()

// Record the actual HTTP response without changing its handling.
type guideWire struct {
	rt            http.RoundTripper
	status, count int
}

func (w *guideWire) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL.Scheme != "http" || req.URL.Hostname() != "127.0.0.1" || req.Method != http.MethodGet {
		return nil, fmt.Errorf("expected loopback HTTP GET")
	}
	w.count++
	resp, err := w.rt.RoundTrip(req)
	if resp != nil {
		w.status = resp.StatusCode
	}
	return resp, err
}

type guideFixture struct {
	gate   *checkpointGate
	pod    *corev1.Pod
	status *corev1.ContainerStatus
	wire   *guideWire
}

func newGuideFixture(t *testing.T, port int, path string, threshold, delay int32) *guideFixture {
	t.Helper()
	if port < 1 || port > 65535 {
		t.Fatal("invalid test port")
	}
	b, err := os.ReadFile(filepath.Join(os.Getenv("SNAPSHOT_GUIDE_CAPTURE"), "qwen3-0.6b-snapshotjob.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var job api.SnapshotJob
	if err := yaml.UnmarshalStrict(b, &job); err != nil {
		t.Fatal(err)
	}
	spec := job.Spec.PodSnapshotTemplate
	if job.Kind != "SnapshotJob" || len(spec.Containers) != 1 || len(spec.TargetContainers) != 1 || spec.TargetContainers[0] != "main" {
		t.Fatal("expected guide SnapshotJob with only main targeted")
	}
	target := spec.Containers[0]
	p := target.CheckpointReadinessProbe
	if target.Name != "main" || p == nil || p.HTTPGet == nil || p.File != nil || p.HTTPGet.Path != "/health" || p.HTTPGet.Port.StrVal != "api" {
		t.Fatal("unexpected guide probe")
	}
	pod := &corev1.Pod{Spec: job.Spec.PodTemplate.Spec, Status: corev1.PodStatus{PodIP: "127.0.0.1"}}
	if original, err := lifecyclehooks.ResolvePort(pod, target.Name, p.HTTPGet.Port); err != nil || original != 8000 {
		t.Fatal("expected api=8000")
	}
	for i := range pod.Spec.Containers {
		c := &pod.Spec.Containers[i]
		if c.Name != target.Name {
			continue
		}
		for j := range c.Ports {
			if c.Ports[j].Name == p.HTTPGet.Port.StrVal {
				c.Ports[j].ContainerPort = int32(port)
			}
		}
	}
	if resolved, err := lifecyclehooks.ResolvePort(pod, target.Name, p.HTTPGet.Port); err != nil || resolved != port {
		t.Fatal("loopback remap failed")
	}
	// Apply the defaults absent in the guide (no API server) before overrides.
	if p.PeriodSeconds != 0 || p.TimeoutSeconds != 0 || p.SuccessThreshold != 0 || p.InitialDelaySeconds != 0 {
		t.Fatal("guide timing settings changed")
	}
	p.PeriodSeconds, p.TimeoutSeconds, p.SuccessThreshold = 1, 1, 1
	if threshold > 0 {
		p.SuccessThreshold = threshold
	}
	p.InitialDelaySeconds = delay
	if path != "" {
		if !strings.HasPrefix(path, "/") || strings.HasPrefix(path, "//") || strings.ContainsAny(path, "?#") {
			t.Fatal("invalid test path")
		}
		p.HTTPGet.Path = path
	}
	client := lifecyclehooks.NewHTTPClient()
	wire := &guideWire{rt: client.Transport}
	client.Transport = wire
	g, err := newCheckpointGate(p, nil, client)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.handler.Check(pod, target.Name); err != nil {
		t.Fatal(err)
	}
	s := &corev1.ContainerStatus{Name: target.Name, ContainerID: "a", Ready: false}
	s.State.Running = &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(guideStart)}
	return &guideFixture{gate: g, pod: pod, status: s, wire: wire}
}

func (f *guideFixture) check(t *testing.T, ms int64) (bool, int64, int) {
	t.Helper()
	before := f.wire.count
	f.wire.status = 0
	ready, next := f.gate.runProbeIfDue(t.Context(), f.pod, f.status, guideStart.Add(time.Duration(ms)*time.Millisecond))
	due := int64(-1)
	if !next.IsZero() {
		due = next.Sub(guideStart).Milliseconds()
	}
	requests := f.wire.count - before
	t.Logf("ms=%d container=%s GET=%d status=%d streak=%d ready=%t next_ms=%d", ms, f.status.ContainerID, requests, f.wire.status, f.gate.successes, ready, due)
	return ready, due, requests
}

func TestLoopbackGuideGate(t *testing.T) {
	// A zero expected status means no HTTP request. next=-1 means no timer.
	type step struct {
		ms     int64
		id     string
		code   int
		streak int32
		ready  bool
		next   int64
	}
	for _, tc := range []struct {
		name             string
		threshold, delay int32
		steps            []step
	}{
		{"preparing_200", 0, 0, []step{{0, "a", 200, 1, true, -1}}},
		{"preparing_200_twice", 2, 0, []step{{0, "a", 200, 1, false, 1000}, {1000, "a", 200, 2, true, -1}}},
		{"unavailable_then_failed_then_healthy", 0, 0, []step{
			{0, "a", 503, 0, false, 1000}, {999, "a", 0, 0, false, 1000}, {1000, "a", 500, 0, false, 2000}, {2000, "a", 200, 1, true, -1}}},
		{"failure_breaks_recovered_streak", 2, 0, []step{
			{0, "a", 503, 0, false, 1000}, {1000, "a", 200, 1, false, 2000}, {1999, "a", 0, 1, false, 2000}, {2000, "a", 500, 0, false, 3000},
			{3000, "a", 200, 1, false, 4000}, {4000, "a", 503, 0, false, 5000}, {5000, "a", 200, 1, false, 6000}, {6000, "a", 200, 2, true, -1}}},
		{"restart_inside_period", 2, 0, []step{
			{0, "a", 200, 1, false, 1000}, {500, "b", 200, 1, false, 1500}, {1000, "b", 0, 1, false, 1500}, {1500, "b", 200, 2, true, -1}}},
		{"restart_with_delay", 2, 1, []step{
			{0, "a", 0, 0, false, 1000}, {1000, "a", 200, 1, false, 2000}, {1100, "b", 0, 0, false, 2100}, {2000, "b", 0, 0, false, 2100},
			{2100, "b", 200, 1, false, 3100}, {3100, "b", 200, 2, true, -1}}},
		{"not_running_then_late_reconcile", 0, 0, []step{
			{0, "", 0, 0, false, -1}, {400, "a", 503, 0, false, 1400}, {1570, "a", 500, 0, false, 2570}, {2500, "a", 0, 0, false, 2570}, {2570, "a", 200, 1, true, -1}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var code, received atomic.Int32
			preparing := strings.HasPrefix(tc.name, "preparing_")
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				received.Add(1)
				if r.URL.Path != "/health" || r.UserAgent() != "snapshot-agent" {
					t.Error("unexpected probe target or agent")
				}
				w.WriteHeader(int(code.Load()))
				if preparing {
					_, _ = w.Write([]byte(`{"state":"preparing"}`))
				}
			}))
			defer srv.Close()
			f := newGuideFixture(t, srv.Listener.Addr().(*net.TCPAddr).Port, "", tc.threshold, tc.delay)
			for _, s := range tc.steps {
				if s.id != f.status.ContainerID {
					f.status.ContainerID = s.id
					f.status.State.Running = nil
					if s.id != "" {
						f.status.State.Running = &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(guideStart.Add(time.Duration(s.ms) * time.Millisecond))}
					}
				}
				before := received.Load()
				code.Store(int32(max(200, s.code)))
				ready, due, n := f.check(t, s.ms)
				want := 0
				if s.code != 0 {
					want = 1
				}
				if n != want || int(received.Load()-before) != want || f.wire.status != s.code || f.gate.successes != s.streak || ready != s.ready || due != s.next {
					t.Fatalf("unexpected gate result, expected %+v", s)
				}
			}
		})
	}
}

// Optional local observer. No sleeping, no simulated HTTP response and no
// assertion that any given service must eventually pass. Stop at first grant.
func TestLoopbackGuideLive(t *testing.T) {
	raw := os.Getenv("SNAPSHOT_GATE_PORT")
	if raw == "" {
		t.Skip("no local service configured")
	}
	port, err := strconv.Atoi(raw)
	if err != nil {
		t.Fatal("invalid port")
	}
	var threshold int32
	if value := os.Getenv("SNAPSHOT_GATE_THRESHOLD"); value != "" {
		n, err := strconv.ParseInt(value, 10, 32)
		if err != nil || n < 1 {
			t.Fatal("invalid threshold")
		}
		threshold = int32(n)
	}
	schedule := os.Getenv("SNAPSHOT_GATE_TIMES_MS")
	if schedule == "" {
		schedule = "0"
	}
	f := newGuideFixture(t, port, os.Getenv("SNAPSHOT_GATE_PATH"), threshold, 0)
	prev := int64(-1)
	for _, entry := range strings.Split(schedule, ",") {
		ms, err := strconv.ParseInt(entry, 10, 32)
		if err != nil || ms < 0 || ms < prev {
			t.Fatal("expected increasing nonnegative milliseconds")
		}
		prev = ms
		ready, _, n := f.check(t, ms)
		if n > 0 && f.wire.status == 0 {
			t.Fatal("no HTTP response")
		}
		if ready {
			return
		}
	}
}
