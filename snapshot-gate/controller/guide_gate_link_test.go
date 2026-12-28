//go:build snapshot_gate_files_only

// Compiled ONLY by the explicit named-file go test command. These symbols
// satisfy getCheckpointGate, which is deliberately outside this test.
// Full controller package builds use the real Kubernetes side effects instead.
package controller

import (
	"context"
	api "github.com/ai-dynamo/snapshot/api/v1alpha1"
	"github.com/go-logr/logr"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes"
)

const (
	reasonInvalidCheckpointReadinessProbe = "InvalidCheckpointReadinessProbe"
	snapshotEventComponent                = "snapshot"
	waitingForCheckpointReadinessReason   = "WaitingForCheckpointReadiness"
)

type contentStatus struct{}

func (contentStatus) setSnapshotContentFailed(context.Context, *api.PodSnapshotContent, string, error) error {
	panic("unexpected Kubernetes status write")
}
func emitPodEvent(context.Context, kubernetes.Interface, logr.Logger, *corev1.Pod, string, string, string, string) {
	panic("unexpected Kubernetes event write")
}
