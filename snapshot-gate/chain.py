"""Loopback Snapshot -> SGLang replay. Run from the SGLang root via verify.py."""

import argparse
import csv
import hashlib
import inspect
import json
import os
import re
import runpy
import secrets
import socket
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import contextmanager
from http.server import HTTPServer
from pathlib import Path
from types import MethodType

import requests
import uvicorn
import yaml
from relay import handler
from sglang.srt.entrypoints import http_server as api
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager import ServerStatus, TokenizerManager
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs

FIXTURE = runpy.run_path(
    "test/registered/unit/managers/test_scheduler_checkpoint_manager.py"
)
for module in (api, TokenizerControlMixin, FIXTURE["SchedulerCheckpointManager"]):
    if (
        not Path(inspect.getfile(module))
        .resolve()
        .is_relative_to(Path("python").resolve())
    ):
        raise RuntimeError("Wrong SGLang import root")
LOCAL = "127.0.0.1"
HELPERS = {
    1: "1837e0cb49b8195ff3b1a915c19e9d7d47b4964a8de28ee5175f593da55c85b7",
    8: "cb5da6f001c492164c81cac989fe1e726000e03a7bc88fa15c7d87c6357579cc",
}


@contextmanager
def serve(server, target, stop):
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        stop()
        thread.join(5)
        if thread.is_alive():
            raise RuntimeError("server did not stop")


@contextmanager
def engine():
    with socket.socket() as sock:
        sock.bind((LOCAL, 0))
        port = sock.getsockname()[1]
        config = uvicorn.Config(
            api.app,
            loop="asyncio",
            lifespan="off",
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        with serve(
            server,
            lambda: server.run(sockets=[sock]),
            lambda: setattr(server, "should_exit", True),
        ):
            for _ in range(500):
                if server.started:
                    break
                time.sleep(0.01)
            else:
                raise RuntimeError("SGLang HTTP did not start")
            yield port


@contextmanager
def helper(folder, width, port):
    # Verify the entire pinned PR manifest before loading its Python handler.
    raw = (folder / "restore" / f"{width}-gpu.yaml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != HELPERS[width]:
        raise ValueError("Unexpected restore manifest")
    containers = yaml.safe_load(raw)["spec"]["template"]["spec"]["containers"]
    sidecar = next(c for c in containers if c["name"] == "resume")
    source = sidecar["args"][0]
    prefix, start, tail = source.partition(
        'http.server.HTTPServer(("", 8001), Resume).serve_forever()'
    )
    if not start or tail.strip() or prefix.count("127.0.0.1:8000") != 1:
        raise ValueError("Unexpected helper layout")
    values = {}
    exec(
        compile(
            prefix.replace("127.0.0.1:8000", f"127.0.0.1:{port}"), "<resume>", "exec"
        ),
        values,
    )
    with HTTPServer((LOCAL, 0), values["Resume"]) as server:
        with serve(server, lambda: server.serve_forever(0.05), server.shutdown):
            yield server.server_port


def setup(case, tp):
    pipeline = case.startswith("pp_")
    single = case.startswith("single_")
    if pipeline:
        lagging = {"idle": False}
        if case == "pp_failed":
            lagging["release_error"] = RuntimeError("injected release failure")
        ranks, request, step, events, replies = FIXTURE["_pipeline"]({}, lagging)
        tok = FIXTURE["_server"](True)[0]

        async def communicate(obj):
            out = request(obj.req_type)
            if out is None:
                step()
                out = replies.pop()
            return [out]

        tok.checkpoint_communicator = communicate

        def advance():
            ranks[1]._is_fully_idle.return_value = True
            step()
    else:
        drained = (True,) if case == "idle" else ((False,) if single else (True, False))
        tok, ranks, events = FIXTURE["_server"](
            *drained,
            tp_size=tp,
            release_error=RuntimeError("injected release failure")
            if case == "single_failed"
            else None,
        )

        def advance():
            if case != "idle":
                for rank in ranks[-tp:]:
                    rank._is_fully_idle.return_value = True
                FIXTURE["_on_ranks"](*[rank.check_pending for rank in ranks[-tp:]])

    # The upstream fixture records pause/continue but has no serving flag.
    # Mirror just this flag so TokenizerManager.is_ready sees the transition.
    pause, resume = tok.pause_generation, tok.continue_generation

    async def pause_and_mark(req):
        await pause(req)
        tok.is_pause = True

    async def continue_and_mark(req):
        await resume(req)
        tok.is_pause = False

    tok.pause_generation = pause_and_mark
    tok.continue_generation = continue_and_mark
    tok.gracefully_exit = False
    tok.server_status = ServerStatus.Starting
    for name in ("checkpoint_prepare", "checkpoint_state", "checkpoint_restore"):
        setattr(tok, name, MethodType(getattr(TokenizerControlMixin, name), tok))
    for name in ("is_healthy", "is_ready"):
        setattr(tok, name, MethodType(getattr(TokenizerManager, name), tok))
    api.set_global_state(api._GlobalState(tok, None, {}))
    return tok, ranks, events, advance


class Replay:
    def __init__(self, cli, manifest, args, token, relay_port, hook_port):
        self.cli, self.manifest = cli, manifest
        self.args = args
        self.admin = {"Authorization": "Bearer " + token}
        self.relay_port, self.hook_port = relay_port, hook_port
        self.label = manifest.name.removesuffix("-snapshotjob.yaml")
        self.root = args.url()
        if self.root != f"http://{LOCAL}:{args.port}":
            raise RuntimeError("Expected local engine")
        config = yaml.safe_load(manifest.read_bytes())["spec"]["podTemplate"]["spec"]
        main = next(c for c in config["containers"] if c["name"] == "main")
        flags = main["args"]
        assert (
            "--checkpoint-prepare-on-startup" in flags
            and "--enable-memory-saver" in flags
        )
        assert "--pp-size" not in flags and "--dp-size" not in flags
        assert any(
            x["name"] == "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"
            and x["value"] == "false"
            for x in main["env"]
        )
        self.tp = (
            int(flags[flags.index("--tp-size") + 1]) if "--tp-size" in flags else 1
        )

    def probe(self, mode):
        port = {"confirmed": self.relay_port, "notify": self.hook_port}.get(
            mode, self.args.port
        )
        cmd = [self.cli, "--manifest", self.manifest, "--port", str(port)]
        if mode == "confirmed":
            cmd.extend(["--path", "/capture-ready"])
        elif mode == "unsigned":
            cmd.extend(["--path", "/checkpoint/status"])
        elif mode == "notify":
            cmd.append("--notify")
        elif mode != "health":
            raise ValueError(mode)
        out = json.loads(subprocess.check_output(cmd, timeout=35))
        if out["status"] == 0 or out["timeout"]:
            raise RuntimeError("Unexpected transport error")
        assert out["ready"] == (200 <= out["status"] < 300)
        assert out["manifest_path"] == ("/resume" if mode == "notify" else "/health")
        assert out["period_seconds"] == out["success_threshold"] == 1
        assert out["timeout_seconds"] == (30 if mode == "notify" else 1)
        return out["status"]

    def status(self):
        result = requests.get(
            self.root + "/checkpoint/status", headers=self.admin, timeout=4
        )
        return result.status_code, result.json()["state"]

    def ready(self):
        return requests.get(self.root + "/ready", timeout=4).status_code

    def start(self, case):
        tok, ranks, events, advance = setup(case, self.tp)
        assert self.probe("health") == 503
        # Isolate the framework's fatal startup action from the test runner.
        # Unexpected startup failure must fail the test.
        from unittest.mock import patch

        with patch.object(
            api, "kill_process_tree", side_effect=RuntimeError("startup failed")
        ):
            api._mark_server_up(self.args)
        assert tok.server_status == ServerStatus.Up
        assert self.ready() == 503
        if case in ("pp_failed", "pp_fast", "single_failed"):
            advance()
        return ranks, events, advance

    def manual(self, expected):
        # Execute the exact PR documentation check, changing only the loopback port.
        proc = subprocess.run(
            [sys.executable, "-I", "-"],
            input=manual_check.replace(
                '"127.0.0.1", 8000,', f'"127.0.0.1", {self.args.port},'
            ),
            capture_output=True,
            text=True,
            timeout=6,
        )
        if (
            proc.stdout.strip() != f"{expected[0]} {expected[1]}"
            or proc.returncode != int(expected != (200, "prepared"))
        ):
            raise RuntimeError(
                "Manual command result disagrees with authenticated status"
            )
        return proc.returncode

    def controller(self, gate, case, state):
        # Replay a real runProbeIfDue cadence while holding the scheduler state fixed.
        for path, threshold, port in (
            ("/health", 1, self.args.port),
            ("/health", 2, self.args.port),
            ("/checkpoint/status", 1, self.args.port),
            ("/capture-ready", 1, self.relay_port),
        ):
            env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_")}
            env.update(
                SNAPSHOT_GATE_PORT=str(port),
                SNAPSHOT_GATE_PATH=path,
                SNAPSHOT_GATE_THRESHOLD=str(threshold),
                SNAPSHOT_GATE_TIMES_MS="0,999,1000",
                SNAPSHOT_GUIDE_CAPTURE=str(self.manifest.parent),
            )
            log = subprocess.check_output(
                [gate, "-test.v", "-test.run=^TestLoopbackGuideLive$"],
                env=env,
                text=True,
                timeout=8,
            )
            lines = re.findall(
                r"ms=(\d+) container=a GET=(\d+) status=(\d+) streak=(\d+) ready=(\w+) next_ms=(-?\d+)",
                log,
            )
            expected = path == "/health" or (
                path == "/capture-ready" and state == "prepared"
            )
            assert len(lines) == (1 if expected and threshold == 1 else 3)
            assert (lines[-1][4] == "true") == expected
            if len(lines) == 3:
                assert lines[1][:3] == ("999", "0", "0")
            for row in lines:
                yield case, state, path, threshold, *row

    def trace(self, case, gate, controller):
        ranks, events, advance = self.start(case)
        # Independent probe alternatives observe the same stationary state.
        # No restore notification is sent here. One index is one logical poll.
        consecutive = 0
        for tick in range(3):
            if tick == 2 and case not in ("pp_failed", "pp_fast", "single_failed"):
                advance()
            code, state = self.status()
            if tick == 0 and self.tp == 1:
                controller.extend(self.controller(gate, case, state))
            health = self.probe("health")
            unsigned = self.probe("unsigned")
            gate = self.probe("confirmed")
            consecutive = consecutive + 1 if health == 200 else 0
            assert unsigned == 401 and health == 200
            assert (gate == 204) == (code == 200 and state == "prepared")
            yield (
                self.label,
                case,
                tick,
                state,
                code,
                health,
                int(consecutive >= 2),
                unsigned,
                gate,
                self.ready(),
                events.count("release"),
                self.manual((code, state)),
            )

    def handoff(self, case, mode):
        ranks, events, advance = self.start(case)
        # A fresh engine fixture for each policy. Freeze/dump/restore is an
        # explicit zero-delay cut, not a GPU snapshot. Every notification is
        # the real Go HTTPPostRestore -> manifest helper -> SGLang route.
        probes = []
        hooks = []
        first_cut = ranks_at_cut = first_effects = after_first = "-"
        admitted = -1
        for tick in range(3):
            if tick == 2 and case not in ("pp_failed", "pp_fast", "single_failed"):
                advance()
            if admitted < 0:
                probes.append(self.probe(mode))
                if probes[-1] // 100 != 2:
                    continue
                admitted = tick
                first_cut = self.status()[1]
                ranks_at_cut = "|".join(r.state.value for r in ranks)
            prior = events.count("resume_kv")
            hooks.append(self.probe("notify"))
            if len(hooks) == 1:
                first_effects = events.count("resume_kv") - prior
                after_first = "|".join(r.state.value for r in ranks)
            if hooks[-1] == 200:
                break
        ready = self.ready()
        assert (ready == 200) == (bool(hooks) and hooks[-1] == 200)
        if mode == "confirmed":
            assert (first_cut == "prepared" and hooks == [200]) or (
                case.endswith("_failed") and not hooks
            )
        return (
            self.label,
            case,
            mode,
            admitted,
            "|".join(map(str, probes)),
            first_cut,
            ranks_at_cut,
            "|".join(map(str, hooks)),
            first_effects,
            after_first,
            ready,
        )

    def race(self):
        # Pause a hypothetical startup waiter between its prepare POST and
        # its first status GET. Let a second, protocol-compliant caller win.
        tok, _, _, advance = setup("pp_lag", 1)
        assert api._prepare_on_startup(self.args)
        assert tok.server_status == ServerStatus.Starting
        initial = self.status()
        advance()
        external = self.status()
        assert external == (200, "prepared")
        before = self.probe("confirmed")
        restored = self.probe("notify")
        late = self.status()
        assert before == 503 and restored == 200 and late == (503, "running")
        return initial + external + (before, restored) + late


def write(path, header, data):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(data)


def main(args):
    global manual_check
    if not __debug__:
        raise RuntimeError("Verification needs Python assertions")
    guide = args.manual.read_bytes()
    if (
        hashlib.sha256(guide).hexdigest()
        != "f97624dcfa1322956248946ba68f64364d05d97fd30e882d4070f1b9bd671710"
    ):
        raise ValueError("Unexpected guide diff")
    manual_check = textwrap.dedent(
        guide.decode().split("python3 - <<'PY'\n")[-1].split("\n   PY\n")[0]
    )
    token = secrets.token_hex(24)
    os.environ["SGLANG_ADMIN_API_KEY"] = token
    rows, chains, races, controller = [], [], [], []
    with engine() as port, HTTPServer((LOCAL, 0), handler(port, token)) as relay:
        cfg = ServerArgs(
            model_path="dummy",
            host=LOCAL,
            port=port,
            enable_memory_saver=True,
            checkpoint_prepare_on_startup=True,
            admin_api_key=token,
        )
        publish(cfg, role="tokenizer")
        with serve(relay, lambda: relay.serve_forever(0.05), relay.shutdown):
            for name, width in [
                ("qwen3-0.6b", 1),
                ("glm-5.3", 8),
                ("deepseek-v4.1-flash", 8),
            ]:
                manifest = args.folder / "capture" / (name + "-snapshotjob.yaml")
                with helper(args.folder, width, port) as hook:
                    replay = Replay(
                        args.probe, manifest, cfg, token, relay.server_port, hook
                    )
                    assert replay.tp == width
                    cases = ["idle"]
                    if width == 1:
                        cases += [
                            "single_busy",
                            "single_failed",
                            "dp_lag",
                            "pp_fast",
                            "pp_lag",
                            "pp_failed",
                        ]
                    for case in cases:
                        print(name, case, flush=True)
                        rows.extend(replay.trace(case, args.gate, controller))
                        for mode in ("health", "confirmed"):
                            chains.append(replay.handoff(case, mode))
                    if width == 1:
                        races.append(replay.race())
    args.out.mkdir(parents=True, exist_ok=True)
    write(
        args.out / "controller.csv",
        "case state path threshold ms get code streak passed next_ms",
        controller,
    )
    write(
        args.out / "observations.csv",
        "recipe case tick state status health health_twice unsigned confirmed ready release_callbacks manual_exit",
        rows,
    )
    write(
        args.out / "handoff.csv",
        "recipe case mode admitted_tick probes at_cut rank_states hooks first_resumes after_first ready",
        chains,
    )
    write(
        args.out / "race.csv",
        "initial reply external state confirmed restore late observed",
        races,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("probe", "gate", "folder", "manual", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
