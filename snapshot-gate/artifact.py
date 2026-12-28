"""Read only public, aggregate timing fields from the pinned Snapshot CI artifact."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

DIGEST = "6594ce70c8d45ed74a93cd85daaa7218652a55c6be42baf05028d815a1b33951"


def read_report(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected GitHub Actions artifact 16676963696")
    with ZipFile(path) as data:
        record = json.loads(data.read(data.namelist()[0]))
    env = record["environment"]
    events = {e["name"]: e["offsetSeconds"] for e in record["events"]}
    wanted = (
        "source.ready",
        "checkpoint.requested",
        "checkpoint.ready",
        "restore.requested",
        "traffic.ready",
        "inference.verified",
    )
    return dict(
        run=49109036532,
        job=151070382074,
        artifact=16676963696,
        sha256=DIGEST,
        commit=record["source"]["commit"],
        outcome=record["outcome"],
        model=env["model"],
        device=env["sourceNodeGpuProduct"],
        tp=env["comparisonDimensions"]["tensorParallelSize"],
        seconds={name: events[name] for name in wanted},
        ready_to_request=round(
            events["checkpoint.requested"] - events["source.ready"], 6
        ),
        requested_to_snapshot=round(
            events["checkpoint.ready"] - events["checkpoint.requested"], 6
        ),
        restore_to_traffic=round(
            events["traffic.ready"] - events["restore.requested"], 6
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(json.dumps(read_report(cli.parse_args().archive), indent=2))
