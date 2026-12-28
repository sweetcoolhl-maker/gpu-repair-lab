"""Check retry sensitivity and compare the real ASGI responses with saved traces."""

import argparse
import csv
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from evidence.run_pytest_matrix import CASE, TEST, digest

HERE = Path(__file__).resolve().parent
LOGS = HERE / "evidence"
PATCH = HERE / "restore.patch"
CONTROL = "python/sglang/srt/managers/tokenizer_control_mixin.py"


def run(root, args, *, extra=None, expected=0):
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        SGLANG_USE_CPU_ENGINE="1" if extra is None else "0",
        PYTHONPATH=str(root / "python"),
    )
    if extra is not None:
        env["PYTHONPATH"] += os.pathsep + str(extra.resolve())
    proc = subprocess.run(
        [sys.executable, "-B", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
    )
    if proc.returncode != expected:
        print(proc.stderr, proc.stdout, file=sys.stderr)
        raise RuntimeError(f"Expected exit {expected}, got {proc.returncode}")
    return proc.stdout


def probe(root, name, extra):
    raw = run(root, [str(HERE / "repro.py")], extra=extra)
    expected = (LOGS / f"http-{name}.csv").read_text()
    if raw != expected:
        print(raw, file=sys.stderr)
        raise ValueError(f"{name} HTTP trace changed")
    rows = list(csv.DictReader(raw.splitlines()))
    print(name, len(rows), "matched HTTP responses", flush=True)


def check_retry_test(root):
    # Negative control, used only in this disposable copy. Refusing RESTORING
    # as well as PREPARING should strand the rank that missed the first restore.
    path = root / CONTROL
    old = "if before.state == CheckpointState.PREPARING:"
    new = "if before.state in (CheckpointState.PREPARING, CheckpointState.RESTORING):"
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError("Expected a single preparing guard")
    path.write_text(source.replace(old, new))
    raw = run(root, ["-m", "pytest", "-p", "no:cacheprovider", "-v", TEST], expected=1)
    cases = dict(CASE.findall(raw))
    failures = [name for name, status in cases.items() if status == "FAILED"]
    if len(cases) != 12 or failures != [
        "test_restore_redelivery_finishes_partial_progress"
    ]:
        print(raw, file=sys.stderr)
        raise ValueError("The negative control did not isolate redelivery")
    print("overbroad guard", len(cases), "tests, only failure", failures[0])


def main(archive, extra):
    matrix = json.loads((LOGS / "matrix.json").read_text())
    if (
        digest(archive) != matrix["archive_sha256"]
        or digest(PATCH) != matrix["patch_sha256"]
    ):
        raise ValueError("Input hashes do not match the recorded revision")
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(archive) as source:
            source.extractall(temp, filter="data")
        root = Path(temp) / ("sglang-" + matrix["upstream"])
        if extra:
            probe(root, "main", extra)
        subprocess.run(
            ["patch", "-s", "-p1"], input=PATCH.read_bytes(), cwd=root, check=True
        )
        for name, expected in matrix["variants"]["all"]["sha256"].items():
            if digest(root / name) != expected:
                raise ValueError(f"Unexpected patched file {name}")
        if extra:
            probe(root, "patched", extra)
        check_retry_test(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--http-extra",
        type=Path,
        help="Include ASGI tests using this dependency directory",
    )
    args = parser.parse_args()
    main(args.archive, args.http_extra)
