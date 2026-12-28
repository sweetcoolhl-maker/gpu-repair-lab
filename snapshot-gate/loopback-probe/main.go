// One HTTP readiness probe or post-restore notification against a loopback SnapshotJob fixture.
// Install in agent/cmd/loopback-probe under the pinned Snapshot checkout.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/ai-dynamo/snapshot/agent/internal/lifecyclehooks"
	api "github.com/ai-dynamo/snapshot/api/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"sigs.k8s.io/yaml"
)

type observation struct {
	ManifestPath        string `json:"manifest_path"`
	ManifestPort        int    `json:"manifest_port"`
	Path                string `json:"path"`
	Status              int    `json:"status"`
	Ready               bool   `json:"ready"`
	Timeout             bool   `json:"timeout"`
	ElapsedUS           int64  `json:"elapsed_us"`
	TimeoutSeconds      int32  `json:"timeout_seconds"`
	PeriodSeconds       int32  `json:"period_seconds"`
	SuccessThreshold    int32  `json:"success_threshold"`
	InitialDelaySeconds int32  `json:"initial_delay_seconds"`
}

// Only observe the response status. The upstream probe owns the verdict.
type statusRecorder struct {
	transport http.RoundTripper
	status    int
}

func (r *statusRecorder) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL.Scheme != "http" || req.URL.Hostname() != "127.0.0.1" {
		return nil, errors.New("non-loopback destination")
	}
	resp, err := r.transport.RoundTrip(req)
	if resp != nil {
		r.status = resp.StatusCode
	}
	return resp, err
}

func validPath(s string) bool {
	u, err := url.ParseRequestURI(s)
	return err == nil && strings.HasPrefix(s, "/") && !strings.HasPrefix(s, "//") && u.RawQuery == "" && u.Fragment == ""
}

func probeOnce(manifest string, port int, override string, notify bool) (out observation, err error) {
	data, err := os.ReadFile(manifest)
	if err != nil {
		return out, errors.New("cannot read manifest")
	}
	var job api.SnapshotJob
	if err = yaml.UnmarshalStrict(data, &job); err != nil {
		return out, fmt.Errorf("cannot decode SnapshotJob: %w", err)
	}
	spec := job.Spec.PodSnapshotTemplate
	if job.Kind != "SnapshotJob" || job.APIVersion != "nvidia.com/v1alpha1" || len(spec.TargetContainers) != 1 || len(spec.Containers) != 1 || spec.TargetContainers[0] != spec.Containers[0].Name {
		return out, errors.New("expected a SnapshotJob with one explicitly configured capture target")
	}
	target := spec.Containers[0]
	if port < 0 || port > 65535 {
		return out, errors.New("invalid loopback port")
	}
	pod := &corev1.Pod{Spec: job.Spec.PodTemplate.Spec, Status: corev1.PodStatus{PodIP: "127.0.0.1"}}
	client := lifecyclehooks.NewHTTPClient()
	rec := &statusRecorder{transport: client.Transport}
	client.Transport = rec
	var actionPort *intstr.IntOrString
	var actionPath *string
	var check func(*corev1.Pod, string) error
	var send func(context.Context) error
	// Apply only the CRD defaults needed for the selected action.
	if notify {
		if target.Lifecycle == nil || target.Lifecycle.PostRestore == nil {
			return out, errors.New("expected lifecycle.postRestore")
		}
		p := target.Lifecycle.PostRestore
		if p.HTTPPost == nil || p.File != nil {
			return out, errors.New("expected lifecycle.postRestore.httpPost")
		}
		out.TimeoutSeconds = max(1, p.TimeoutSeconds)
		out.PeriodSeconds = max(1, p.PeriodSeconds)
		out.SuccessThreshold = 1
		actionPort, actionPath = &p.HTTPPost.Port, &p.HTTPPost.Path
		hook := lifecyclehooks.HTTPPostRestore{Client: client, Action: p.HTTPPost, Timeout: time.Duration(out.TimeoutSeconds) * time.Second}
		check = hook.Check
		send = func(ctx context.Context) error {
			return hook.Notify(ctx, lifecyclehooks.PostRestoreTarget{Pod: pod, Container: target.Name,
				PodIP: func(context.Context) (string, error) { return lifecyclehooks.HTTPTarget(pod) }})
		}
	} else {
		p := target.CheckpointReadinessProbe
		if p == nil || p.HTTPGet == nil || p.File != nil {
			return out, errors.New("expected checkpointReadinessProbe.httpGet")
		}
		out.TimeoutSeconds = max(1, p.TimeoutSeconds)
		out.PeriodSeconds = max(1, p.PeriodSeconds)
		out.SuccessThreshold = max(1, p.SuccessThreshold)
		out.InitialDelaySeconds = p.InitialDelaySeconds
		actionPort, actionPath = &p.HTTPGet.Port, &p.HTTPGet.Path
		probe := lifecyclehooks.HTTPProbe{Client: client, Action: p.HTTPGet}
		check = probe.Check
		send = func(ctx context.Context) error {
			return probe.Probe(ctx, pod, &corev1.ContainerStatus{Name: target.Name}, time.Duration(out.TimeoutSeconds)*time.Second)
		}
	}
	out.ManifestPath = *actionPath
	if !validPath(*actionPath) || (override != "" && !validPath(override)) {
		return out, errors.New("expected a local absolute path without query parameters")
	}
	if override != "" {
		*actionPath = override
	}
	out.Path = *actionPath
	out.ManifestPort, err = lifecyclehooks.ResolvePort(pod, target.Name, *actionPort)
	if err != nil {
		return out, err
	}
	if port != 0 {
		// Remap the loopback fixture, retaining named-port resolution.
		if actionPort.Type == intstr.Int {
			*actionPort = intstr.FromInt32(int32(port))
		} else {
			for i := range pod.Spec.Containers {
				c := &pod.Spec.Containers[i]
				if c.Name != target.Name {
					continue
				}
				for j := range c.Ports {
					if c.Ports[j].Name == actionPort.StrVal {
						c.Ports[j].ContainerPort = int32(port)
					}
				}
			}
		}
	}
	if err = check(pod, target.Name); err != nil {
		return out, err
	}
	started := time.Now()
	err = send(context.Background())
	out.ElapsedUS = time.Since(started).Microseconds()
	out.Status = rec.status
	out.Ready = err == nil
	out.Timeout = errors.Is(err, context.DeadlineExceeded)
	return out, nil
}

func main() {
	manifest := flag.String("manifest", "", "SnapshotJob manifest")
	port := flag.Int("port", 0, "override loopback port, zero uses the manifest")
	path := flag.String("path", "", "override HTTP path")
	notify := flag.Bool("notify", false, "send lifecycle.postRestore.httpPost instead of the checkpoint probe")
	flag.Parse()
	result, err := probeOnce(*manifest, *port, *path, *notify)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if err := json.NewEncoder(os.Stdout).Encode(result); err != nil {
		os.Exit(3)
	}
}
