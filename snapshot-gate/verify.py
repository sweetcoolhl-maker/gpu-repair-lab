"""Rebuild the Snapshot hooks, then replay the guide against original SGLang trees."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from artifact import read_report

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
GUIDE = Path("docs/using-snapshot/sglang")
TESTS = [
    "test/registered/unit/entrypoints/test_ready.py",
    "test/registered/unit/managers/test_scheduler_checkpoint_manager.py",
]
REPORT = HERE / "evidence"


def invoke(args, cwd, env, timeout=210):
    run = subprocess.run(
        args,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    if run.returncode:
        print(run.stdout[-3200:], file=sys.stderr)
        raise RuntimeError(f"Failed in {cwd.name}, status {run.returncode}")
    return run.stdout


def unpack(key, root, cache):
    pin = SOURCES[key]
    archive = cache / (key + ".tgz")
    if not archive.exists():
        url = f"https://codeload.github.com/{pin['repo']}/tar.gz/{pin['commit']}"
        with urllib.request.urlopen(url, timeout=180) as handle:
            raw = handle.read()
        if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
            raise ValueError("Source mismatch for " + key)
        archive.write_bytes(raw)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError("Unexpected archive " + key)
    with tarfile.open(archive) as data:
        data.extractall(root, filter="data")
    out = root / key
    (root / (pin["repo"].split("/")[-1] + "-" + pin["commit"])).rename(out)
    return out


def equal(a, b):
    if a.read_bytes() != b.read_bytes():
        raise ValueError(f"Unexpected difference between {a} and {b}")


def build(root, guide, snap, env):
    agent = snap / "agent"
    cli = agent / "cmd" / "loopback-probe"
    ctrl = agent / "internal" / "controller"
    for rel in (
        "api/v1alpha1/container_config_types.go",
        "agent/internal/controller/checkpoint_readiness.go",
        "agent/internal/controller/post_restore.go",
    ):
        equal(snap / rel, guide / rel)
    for item in (agent / "internal" / "lifecyclehooks").glob("*.go"):
        equal(item, guide / item.relative_to(snap))
    cli.mkdir()
    for subdir, dest in (("controller", ctrl), ("loopback-probe", cli)):
        for src in (HERE / subdir).glob("*.go"):
            shutil.copyfile(src, dest / src.name)
    env.update(
        GOWORK="off",
        GOTOOLCHAIN="local",
        CGO_ENABLED="0",
        SNAPSHOT_GUIDE_CAPTURE=str(guide / GUIDE / "capture"),
    )
    go_test = ["go", "test", "-mod=readonly", "-count=1", "-v"]
    out = invoke(
        go_test + ["./internal/lifecyclehooks", "./cmd/loopback-probe"], agent, env, 600
    )
    if "PASS: TestGuideNotify" not in out or "PASS: TestGuideProbe" not in out:
        raise ValueError("Missing hook tests")
    invoke(
        [
            "go",
            "build",
            "-mod=readonly",
            "-trimpath",
            "-o",
            root / "probe",
            "./cmd/loopback-probe",
        ],
        agent,
        env,
        600,
    )
    files = ["checkpoint_readiness.go", "guide_gate_test.go", "guide_gate_link_test.go"]
    out = invoke(go_test + ["-run", "^TestLoopbackGuideGate$", *files], ctrl, env, 600)
    if out.count("PASS: TestLoopbackGuideGate/") != 7:
        raise ValueError("Missing controller tests")
    invoke(
        ["go", "test", "-mod=readonly", "-c", "-o", root / "gate", *files],
        ctrl,
        env,
        600,
    )
    print("Snapshot hooks, manifest tests and 7 controller cases passed", flush=True)


def replay(root, args):
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        SGLANG_USE_CPU_ENGINE="0",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NO_PROXY="localhost,127.0.0.1",
        SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="false",
    )
    cache = args.cache or root
    cache.mkdir(parents=True, exist_ok=True)
    guide = unpack("guide", root, cache)
    snap = unpack("snap", root, cache)
    invoke(["patch", "-s", "-p1", "-i", HERE / "guide.patch"], guide, env)
    manual = guide / GUIDE.parent / "supported-frameworks" / "sglang.md"
    build(root, guide, snap, env)
    for name in ("sg", "sgfix", "night", "release"):
        if name == "sgfix":
            tree = root / "sg"
            invoke(
                [
                    "patch",
                    "-s",
                    "-p1",
                    "-i",
                    HERE.parent / "sglang-restore" / "restore.patch",
                ],
                tree,
                env,
            )
        else:
            tree = unpack(name, root, cache)
        env["PYTHONPATH"] = os.pathsep.join([str(tree / "python"), str(args.extra)])
        if name in ("sg", "sgfix"):
            tests_env = dict(
                env, PYTHONPATH=env["PYTHONPATH"] + os.pathsep + str(args.test_extra)
            )
            result = invoke(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    "-q",
                    *TESTS,
                ],
                tree,
                tests_env,
            )
            if ("15 passed" if name == "sg" else "17 passed") not in result:
                raise ValueError(result[-400:])
            print(name, result.strip().splitlines()[-1], flush=True)
        out = root / ("output-" + name)
        invoke(
            [
                sys.executable,
                "-B",
                HERE / "chain.py",
                "--gate",
                root / "gate",
                "--probe",
                root / "probe",
                "--folder",
                guide / GUIDE,
                "--manual",
                manual,
                "--out",
                out,
            ],
            tree,
            env,
        )
        for file in ("observations.csv", "controller.csv", "race.csv", "handoff.csv"):
            ref = (
                "restore-patch.csv"
                if name == "sgfix" and file == "handoff.csv"
                else file
            )
            equal(out / file, REPORT / ref)
        print(name, "all four traces match", flush=True)
    if args.ci:
        if read_report(args.ci) != json.loads((REPORT / "public-ci.json").read_text()):
            raise ValueError("GPU CI summary differs")
        print("CI event offsets matched", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "extra", "test-extra", "ci"):
        p.add_argument(
            "--" + k,
            type=lambda s: Path(s).resolve(),
            required=k in ("extra", "test-extra"),
        )
    with tempfile.TemporaryDirectory() as scratch:
        replay(Path(scratch), p.parse_args())
