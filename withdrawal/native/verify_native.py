"""Check the complete withdrawal matrix and per-batch counters without a GPU."""
from pathlib import Path
import json
import re
import sys


def check(test):
    assert test["runtime"] == "1.8.0"
    assert test["warmup"] == [2, 2] and test["reaped"] and test["a_business_delta"] == 0
    grace = test["grace_seconds"]
    assert test["drain_http"] == (202 if grace else 200)
    assert test["drain_reason"] == ("routing_grace" if grace else None)
    second = "live2" if "observe" in test else "stale"
    sequence = [] if test["exit_first"] else [("drained", p) for p in ("live", second)] * 2
    sequence += [("exited", p) for p in ("live", second)]
    assert len(test["batches"]) == len(sequence)
    total_b, rejected = 2, 0
    successes = {("drained", "live"): 0, ("drained", second): 0,
                 ("exited", "live"): 0, ("exited", second): 0}
    for row, key in zip(test["batches"], sequence):
        assert (row["phase"], row["frontend"]) == key and len(row["http"]) == 4
        count = row["http"].count(200)
        successes[key] += count
        total_b += count
        assert row["b_business"] == total_b
        if key[0] == "drained":
            assert row["a_rejected"] >= rejected
            rejected = row["a_rejected"]
    assert test["a_rejected"] == rejected
    if "scheduled" in test:
        assert test["migration_limit"] or not test["scheduled"]
    sequence_codes = [code for batch in test["batches"] for code in batch["http"]]
    assert test["trace_count"] == 4 + len(sequence_codes)
    assert [event["reason"] for event in test["events"] if event["scheduled"]] == test["scheduled"]
    assert [event["reason"] for event in test["events"] if not event["scheduled"]] == test["exhausted"]
    for event in test["events"]:
        assert 1 <= event["request"] <= len(sequence_codes)
        assert 0 <= event["attempt"] <= test["migration_limit"]
        assert event["tokens_completed"] >= 0
        if not event["scheduled"]:
            assert sequence_codes[event["request"] - 1] >= 400
    if "observe" in test:
        observed = test["members_b_only_ms"]
        assert set(observed) == {"live", "live2"}
        assert 0 < test["drained_ms"] <= test["reaped_ms"]
        if test["closed_early"]:
            assert test["observe"] == "ack" and max(observed.values()) <= test["drained_ms"]
        if test["observe"] == "passive":
            assert not test["closed_early"]
        assert test["migration_limit"] == 0
    return list(successes.values())


def summarize_log(path):
    content = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(errors="replace"))
    records = [json.loads(line) for line in content.splitlines() if line.startswith('{"runtime":')]
    assert len(records) == 1, path
    row = records[0]
    for key, label in [("scheduled", "retry scheduled"), ("exhausted", "retries exhausted")]:
        row[key] = re.findall('migration ' + label + ' .*?migration.reason="([a-z_]+)"', content)
    # Join requests, retry decisions and replies by the HTTP span ID.
    # Discard the IDs and raw messages so the output contains no process or network identifiers.
    def span(line):
        return re.findall(r"request_id=([a-zA-Z0-9-]+)", line)[-1]

    chats = [line for line in content.splitlines() if "uri=/v1/chat/completions" in line]
    ingress = [span(line) for line in chats if "dynamo_metrics::request: request received" in line]
    replies = {span(line): int(re.search(r"status=(\d+)", line).group(1))
               for line in chats if "http response sent" in line}
    expected = [200] * 4 + [code for b in row["batches"] for code in b["http"]]
    assert len(set(ingress)) == len(ingress) and set(ingress) == set(replies)
    assert [replies[key] for key in ingress] == expected
    row["trace_count"] = len(ingress)
    row["events"] = []
    for line in chats:
        if "migration retry scheduled" not in line and "migration retries exhausted" not in line:
            continue
        row["events"].append({
            "request": ingress.index(span(line)) + 1 - 4,
            "scheduled": "migration retry scheduled" in line,
            "reason": re.search(r'migration.reason="([a-z_]+)"', line).group(1),
            "attempt": int(re.search(r"request.attempt=(\d+)", line).group(1)),
            "tokens_completed": int(re.search(r"migration.tokens_completed=(\d+)", line).group(1)),
        })
    check(row)
    return row


if __name__ == "__main__":
    if sys.argv[1:]:
        for file in sys.argv[1:]:
            print(json.dumps(summarize_log(Path(file)), separators=(",", ":")))
    else:
        records = Path(__file__).with_name("native-results.jsonl").read_text().splitlines()
        cases = set()
        print("grace migration exit_first | drained live stale | exited live stale | rejected retries")
        for line in records:
            r = json.loads(line)
            key = (r["grace_seconds"], r["migration_limit"], r["exit_first"])
            assert key not in cases
            cases.add(key)
            print(*key, "|", *check(r), "|", r["a_rejected"], len(r["scheduled"]))
        assert cases == {(g, m, False) for g in (0, 5) for m in (0, 1)} | {(5, m, True) for m in (0, 1)}

        controls = Path(__file__).with_name("observer-results.jsonl").read_text().splitlines()
        seen = set()
        print("observer grace | drained live live2 | exited live live2 | drained_ms reaped_ms")
        for line in controls:
            r = json.loads(line)
            key = (r["observe"], r["grace_seconds"])
            assert key not in seen
            seen.add(key)
            print(*key, "|", *check(r), "|", r["drained_ms"], r["reaped_ms"])
        assert seen == {("ack", 5), ("passive", 5), ("passive", 0)}
