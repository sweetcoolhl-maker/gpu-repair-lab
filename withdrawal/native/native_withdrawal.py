#!/usr/bin/env python3
"""Two real Dynamo HTTP frontends, two CPU workers, one delayed deletion.

Run in a disposable Linux network namespace or VM with only loopback enabled.
See README.md for pinned runtime, source and protocol. No model weights required.
"""
import argparse
import asyncio
from contextlib import ExitStack
from hashlib import sha256
from http.client import HTTPConnection
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time


def discovery_mirror(source, live, delayed):
    """Load only the verified upstream test class without pytest dependencies."""
    rel = "tests/runtime/test_worker_withdrawal_e2e.py"
    blob = (source / rel).read_bytes()
    if sha256(blob).hexdigest() != FILES[rel]:
        raise RuntimeError("Unexpected mirror source")
    namespace = {"Path": Path, "threading": threading}
    exec(compile(b"".join(blob.splitlines(True)[39:82]), rel, "exec"), namespace)
    return namespace["_DiscoveryMirror"](live, delayed)


def add_test_gate(worker, base):
    # Only for observer experiments. Both control and treatment load the same fixture.
    hook = """
    async def close_gate(body):
        import math
        import time
        async with controller._lock:
            current = await controller.status({})
            deadline = controller._admission_deadline
            if (body.get("a") == str(endpoint.connection_id())
                    and current["reason"] == "routing_grace"
                    and deadline is not None and math.isfinite(deadline)
                    and deadline > time.monotonic()):
                controller._admission_deadline = time.monotonic()
                return {"closed_early": True}
            return {"closed_early": False}

    runtime.register_engine_route("test/close", close_gate)
"""
    anchor = '    runtime.register_engine_route("test/state", state)'
    text = worker.read_text()
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected worker fixture")
    copy = base / "test_worker.py"
    copy.write_text(text.replace(anchor, hook + anchor))
    return copy


async def frontend(port, migration):
    from dynamo.llm import (EngineType, EntrypointArgs, RouterConfig, RouterMode,
                            make_engine, run_input)
    from dynamo.runtime import DistributedRuntime
    rt = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp",
                            event_plane="zmq", response_plane="tcp")
    if os.environ.get("OBSERVE_DISCOVERY") == "1":
        client = await rt.endpoint("exp.backend.generate").client()

        async def observe(_):
            return {"members": [str(x) for x in client.instance_ids()]}

        rt.register_engine_route("test/members", observe)
    args = EntrypointArgs(EngineType.Dynamic, http_host="127.0.0.1", http_port=port,
                          namespace="exp", router_config=RouterConfig(RouterMode.RoundRobin),
                          migration_limit=migration)
    engine = await make_engine(rt, args)
    await run_input(rt, "http", engine, [])


def request(port, path, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.request("POST" if body is not None else "GET", path,
                     json.dumps(body).encode() if body is not None else None,
                     {"Content-Type": "application/json"})
        res = conn.getresponse()
        return res.status, json.loads(res.read())
    finally:
        conn.close()


def state(port=8031):
    code, data = request(port, "/engine/test/state", {})
    if code != 200:
        raise ValueError(f"Worker state returned {code}")
    return data


def chat(port):
    code, data = request(port, "/v1/chat/completions", {
        "model": "withdrawal-test", "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 2, "stream": False,
    })
    if code == 200 and data["choices"][0]["finish_reason"] != "stop":
        raise RuntimeError("Invalid completion")
    return code


def stop(child):
    if child.poll() is None:
        child.kill()
    child.wait(timeout=10)


def stage(src, base):
    worker = src / "tests/runtime/withdrawal_worker.py"
    model = src / "lib/frontend/llm/tests/data/sample-models/TinyLlama_v1.1"
    for rel, expected in FILES.items():
        path = src / rel
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected source digest for {rel}")
        if rel.startswith("components/src/"):
            dst = base / rel.removeprefix("components/src/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dst)
    return worker, model


def run(opts, base, stack):
    worker, model = stage(opts.source.resolve(), base)
    observing = opts.observe != "off"
    if observing:
        worker = add_test_gate(worker, base)
    live, delayed = base / "live", base / "delayed"
    live.mkdir()
    delayed.mkdir()
    children = []

    def spawn(port, name=None):
        env = dict(os.environ, DYN_SYSTEM_PORT=str(port if name else port + 50),
                   DYN_SYSTEM_HOST="127.0.0.1", DYN_HOST_IP="127.0.0.1",
                   DYN_FILE_KV=str(delayed if port == 8002 and not observing else live),
                   OBSERVE_DISCOVERY="1" if observing else "0",
                   DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS=str(opts.grace),
                   DYN_HEALTH_CHECK_ENABLED="true", DYN_CANARY_WAIT_TIME="1",
                   DYN_RESPONSE_PLANE="tcp", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
                   PYTHONPATH=os.pathsep.join(filter(None, [str(base), os.environ.get("PYTHONPATH")])))
        env.pop("DYN_EXPERIMENTAL_WORKER_WITHDRAWAL", None)
        cmd = ([str(worker), "exp", name, str(model)] if name else
               [str(Path(__file__).resolve()), "--frontend", str(port),
                "--migration", str(opts.migration)])
        child = subprocess.Popen([sys.executable, "-Bu", *cmd], env=env, cwd=base,
                                 stdout=sys.stderr, stderr=sys.stderr)
        children.append(child)
        stack.callback(stop, child)
        return child

    def until(fn):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in children):
                raise RuntimeError("Child exited prematurely")
            try:
                if fn():
                    return
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(.15)
        raise TimeoutError("Readiness deadline")

    a = spawn(8031, "a")
    spawn(8032, "b")
    until(lambda: len(state(8032)["instances"]) == 2 and len(state()["instances"]) == 2)
    spawn(8001)
    spawn(8002)
    if not observing:
        stack.enter_context(discovery_mirror(opts.source, live, delayed))
    ports = {8001: "live", 8002: "live2" if observing else "stale"}
    for port in ports:
        until(lambda: "withdrawal-test" in str(request(port, "/v1/models")[1]))
        if [chat(port), chat(port)] != [200, 200]:
            raise RuntimeError("Warmup failed")
    before = state(), state(8032)
    if [x["business"] for x in before] != [2, 2]:
        raise RuntimeError("Uneven warmup")
    def members(port):
        return set(request(port + 50, "/engine/test/members", {})[1]["members"])

    a_id, b_id = (str(item["worker_id"]) for item in before)
    seen, details = {}, {}
    finished = threading.Event()
    stop_watching = threading.Event()

    def watch():
        while not stop_watching.is_set():
            for port, name in ports.items():
                if name not in seen and members(port) == {b_id}:
                    seen[name] = round((time.monotonic() - start) * 1000, 3)
            if len(seen) == 2:
                finished.set()
                return
            stop_watching.wait(.02)

    if observing:
        until(lambda: all(members(port) == {a_id, b_id} for port in ports))
        watcher = threading.Thread(target=watch, daemon=True)
    start = time.monotonic()
    if observing:
        watcher.start()
        stack.callback(watcher.join, 3)
        stack.callback(stop_watching.set)
    code, drain = request(8031, "/engine/drain", {})
    if code not in (200, 202):
        raise RuntimeError(f"Drain failed {code}")
    closed = False
    if opts.observe == "ack" and finished.wait(max(0, start + opts.grace - time.monotonic())):
        close_status, response = request(8031, "/engine/test/close", {"a": a_id})
        if close_status != 200:
            raise RuntimeError("Fixture closure failed")
        closed = response["closed_early"]
    until(lambda: state()["state"] == "drained")
    drained_ms = round((time.monotonic() - start) * 1000, 3)
    batches = []
    if not opts.exit_first:
        for port in [8001, 8002, 8001, 8002]:
            codes = [chat(port) for _ in range(4)]
            batches.append({"phase": "drained", "frontend": ports[port], "http": codes,
                            "a_rejected": state()["rejected"], "b_business": state(8032)["business"]})
    after = state()
    if after["business"] != before[0]["business"] or after["accepting_requests"]:
        raise RuntimeError("Violation of the worker admission fence")
    a.kill()
    if a.wait(timeout=10) != -signal.SIGKILL:
        raise RuntimeError("Could not confirm worker exit")
    reaped_ms = round((time.monotonic() - start) * 1000, 3)
    for port in ports:
        codes = []
        for _ in range(4):
            try:
                codes.append(chat(port))
            except (OSError, ValueError) as exc:
                codes.append(type(exc).__name__)
        batches.append({"phase": "exited", "frontend": ports[port], "http": codes,
                        "b_business": state(8032)["business"]})
    if observing:
        if not finished.wait(5):
            raise RuntimeError("Observer failed to converge")
        details = {"observe": opts.observe, "closed_early": closed, "members_b_only_ms": seen,
                   "drained_ms": drained_ms, "reaped_ms": reaped_ms}
    return {"runtime": version("ai-dynamo-runtime"), **details, "migration_limit": opts.migration,
            "grace_seconds": opts.grace, "exit_first": opts.exit_first, "drain_http": code,
            "drain_reason": drain["reason"], "a_business_delta": after["business"] - before[0]["business"],
            "warmup": [2, 2], "a_rejected": after["rejected"], "reaped": True, "batches": batches}


FILES = {
    "components/src/dynamo/sglang/__init__.py": "bf7b918a3e25d0ac982408a28586a6c47fc6e9b22e7b076f7fa9d9faad2ec400",
    "components/src/dynamo/sglang/drain.py": "3af800e40180abab8b8dc7042def08d7d2598d8292e69c340269b13979efedfb",
    "components/src/dynamo/sglang/drain_controls.py": "318e32e1c970f39f98565c4f504380a6782b6c51749a5e1e8809d083f82ac50a",
    "components/src/dynamo/sglang/engine_routes.py": "6bcc940f77c948ecb976db80f3b072a3e3860f1309bc8d4b505774bb1d985eb1",
    "components/src/dynamo/common/utils/graceful_shutdown.py": "1a46d792a14b3710ed2364a3790d2d1cd7e31f00999d5f3e8d94b7181dff7804",
    "tests/runtime/test_worker_withdrawal_e2e.py": "e650c8d02ea8c7b62e08a68ea57a9859fb5b2ec91c6b32189640f1abe48ded76",
    "tests/runtime/withdrawal_worker.py": "395ed75e91f0323bc750856b2610113cd2bb94bfdce67cc4a42b41c3833d3ad2",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Dynamo d904f543 source tree")
    parser.add_argument("--migration", type=int, choices=[0, 1], default=1)
    parser.add_argument("--grace", type=int, choices=[0, 5], default=5)
    parser.add_argument("--observe", choices=["off", "passive", "ack"], default="off")
    parser.add_argument("--exit-first", action="store_true")
    parser.add_argument("--frontend", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frontend:
        asyncio.run(frontend(args.frontend, args.migration))
    elif not args.source:
        parser.error("--source is required")
    elif version("ai-dynamo-runtime") != "1.8.0":
        parser.error("Install ai-dynamo-runtime==1.8.0")
    else:
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            result = run(args, Path(directory), stack)
        print(json.dumps(result))
