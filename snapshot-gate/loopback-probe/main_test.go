package main

import (
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

func TestGuideProbe(t *testing.T) {
	dir := os.Getenv("SNAPSHOT_GUIDE_CAPTURE")
	if dir == "" {
		t.Fatal("set SNAPSHOT_GUIDE_CAPTURE to the pinned #1436 capture directory")
	}
	for _, recipe := range []string{"qwen3-0.6b", "deepseek-v4.1-flash", "glm-5.3"} {
		t.Run(recipe, func(t *testing.T) {
			manifest := filepath.Join(dir, recipe+"-snapshotjob.yaml")
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != "GET" || r.UserAgent() != "snapshot-agent" || r.Header.Get("Accept") != "*/*" {
					t.Error("unexpected Snapshot request")
				}
				switch r.URL.Path {
				case "/health":
					w.WriteHeader(200)
					w.Write([]byte(`{"state":"preparing"}`))
				case "/empty":
					w.WriteHeader(204)
				case "/ready":
					w.WriteHeader(503)
				case "/redirect":
					http.Redirect(w, r, "/health", 302)
				case "/timeout":
					select {
					case <-r.Context().Done():
					case <-time.After(2 * time.Second):
					}
				default:
					t.Error("unexpected path")
				}
			}))
			defer srv.Close()
			port := srv.Listener.Addr().(*net.TCPAddr).Port
			for _, tc := range []struct {
				path           string
				code           int
				ready, timeout bool
			}{
				{"", 200, true, false}, {"/empty", 204, true, false}, {"/ready", 503, false, false}, {"/redirect", 302, false, false}, {"/timeout", 0, false, true},
			} {
				before := calls.Load()
				got, err := probeOnce(manifest, port, tc.path, false)
				if err != nil {
					t.Fatal(err)
				}
				if got.ManifestPath != "/health" || got.ManifestPort != 8000 || got.SuccessThreshold != 1 || got.TimeoutSeconds != 1 || got.PeriodSeconds != 1 || got.InitialDelaySeconds != 0 || got.Status != tc.code || got.Ready != tc.ready || got.Timeout != tc.timeout || calls.Load() != before+1 {
					t.Fatalf("unexpected result %+v for %+v", got, tc)
				}
				t.Logf("path=%s status=%d ready=%t timeout=%t", got.Path, got.Status, got.Ready, got.Timeout)
			}
			for _, bad := range []string{"http://localhost/x", "//example.test/", "/a?b=1"} {
				if _, err := probeOnce(manifest, port, bad, false); err == nil {
					t.Error("expected path refusal")
				}
			}
		})
	}
}

func TestGuideNotify(t *testing.T) {
	dir := os.Getenv("SNAPSHOT_GUIDE_CAPTURE")
	if dir == "" {
		t.Fatal("set SNAPSHOT_GUIDE_CAPTURE to the pinned #1436 capture directory")
	}
	for _, recipe := range []string{"qwen3-0.6b", "deepseek-v4.1-flash", "glm-5.3"} {
		t.Run(recipe, func(t *testing.T) {
			manifest := filepath.Join(dir, recipe+"-snapshotjob.yaml")
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != "POST" || r.UserAgent() != "snapshot-agent" || r.Header.Get("Authorization") != "" || r.ContentLength != 0 {
					t.Error("unexpected Snapshot notification")
				}
				switch r.URL.Path {
				case "/resume":
					w.WriteHeader(204)
				case "/rejected":
					w.WriteHeader(409)
				case "/failed":
					w.WriteHeader(503)
				case "/moved":
					http.Redirect(w, r, "/resume", 302)
				default:
					t.Error("unexpected path")
				}
			}))
			defer srv.Close()
			port := srv.Listener.Addr().(*net.TCPAddr).Port
			for _, tc := range []struct {
				path  string
				code  int
				ready bool
			}{{"", 204, true}, {"/rejected", 409, false}, {"/failed", 503, false}, {"/moved", 302, false}} {
				before := calls.Load()
				got, err := probeOnce(manifest, port, tc.path, true)
				if err != nil {
					t.Fatal(err)
				}
				if got.ManifestPath != "/resume" || got.ManifestPort != 8001 || got.TimeoutSeconds != 30 || got.PeriodSeconds != 1 || got.Status != tc.code || got.Ready != tc.ready || got.Timeout || calls.Load() != before+1 {
					t.Fatalf("unexpected notification %+v for %+v", got, tc)
				}
				t.Logf("path=%s status=%d ready=%t timeout=%t", got.Path, got.Status, got.Ready, got.Timeout)
			}
		})
	}
}
