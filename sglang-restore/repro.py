"""Replay the SGLang checkpoint routes in process, from an SGLang checkout."""

import asyncio
import csv
import inspect
import runpy
import secrets
import sys
from pathlib import Path
from types import MethodType

import httpx
from sglang.srt.entrypoints import http_server as api
from sglang.srt.managers.io_struct import CheckpointReqInput, CheckpointReqType
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs

TEST = "test/registered/unit/managers/test_scheduler_checkpoint_manager.py"
fixture = runpy.run_path(TEST)
for cls in (api, TokenizerControlMixin, fixture["SchedulerCheckpointManager"]):
    if (
        not Path(inspect.getfile(cls))
        .resolve()
        .is_relative_to(Path("python").resolve())
    ):
        raise RuntimeError("Set PYTHONPATH to the checkout's python directory")


async def replay(client, scenario):
    if scenario == "failed_tp":
        tok, ranks, events = fixture["_server"](
            True, tp_size=2, release_error=RuntimeError("oom")
        )
    else:
        tok, ranks, events = fixture["_server"](True, scenario == "partial")
    for name in ("checkpoint_prepare", "checkpoint_state", "checkpoint_restore"):
        setattr(tok, name, MethodType(getattr(TokenizerControlMixin, name), tok))
    api.set_global_state(api._GlobalState(tok, None, {}))

    def drain():
        ranks[1]._is_fully_idle.return_value = True
        fixture["_on_ranks"](ranks[1].check_pending)

    # Count real control requests. In the boundary case only, let the laggard
    # drain between the preflight read and the decision to dispatch.
    send = tok.checkpoint_communicator
    commands = []
    armed = False

    async def observe(msg):
        nonlocal armed
        commands.append(msg.req_type.name)
        answers = await send(msg)
        if armed and msg.req_type == CheckpointReqType.STATE:
            armed = False
            drain()
        return answers

    tok.checkpoint_communicator = observe
    rows = []

    async def request(route):
        method = "GET" if route == "status" else "POST"
        commands.clear()
        events.clear()
        response = await client.request(method, "/checkpoint/" + route)
        data = response.json()
        rows.append(
            (
                scenario,
                route,
                response.status_code,
                data["state"],
                ranks[0].state.value,
                ranks[1].state.value,
                "|".join(commands),
                "|".join(events),
                data["message"],
            )
        )

    await request("prepare")
    if scenario == "partial":
        # Deliver a restore to just one rank before retrying through the API.
        ranks[0].handle(CheckpointReqInput(req_type=CheckpointReqType.RESTORE))
    await request("status")
    if scenario in ("early", "boundary"):
        armed = scenario == "boundary"
        await request("restore")
        if scenario == "early":
            drain()
        await request("status")
    elif scenario == "poll":
        drain()
        await request("status")
    await request("restore")
    await request("restore")
    return rows


async def main():
    token = secrets.token_hex(24)
    publish(ServerArgs(model_path="dummy", admin_api_key=token), role="tokenizer")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        (
            "case",
            "route",
            "code",
            "reply",
            "rank0",
            "rank1",
            "rpc",
            "callbacks",
            "message",
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app),
        base_url="http://testserver",
        headers={"Authorization": "Bearer " + token},
    ) as client:
        for case in ("poll", "early", "boundary", "partial", "failed_tp"):
            out.writerows(await replay(client, case))


if __name__ == "__main__":
    asyncio.run(main())
