"""Pair the controlled cases. Report counts by stratum and timing assumptions."""

import csv
import io
from pathlib import Path
import sys

E = Path(__file__).resolve().parent / "evidence"


def rows(name):
    with (E / name).open() as f:
        return list(csv.DictReader(f))


def group(case):
    if case == "idle":
        return "guide_idle"
    if case.startswith("single"):
        return "one_rank_injected"
    return "changed_layout"


def paired():
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        "engine stratum probe cases admitted not_prepared rejected_hooks partial_on_refusal ready_at_end".split()
    )
    for engine, name in (
        ("stock", "handoff.csv"),
        ("restore_patch", "restore-patch.csv"),
    ):
        records = rows(name)
        for stratum in (
            "guide_idle",
            "one_rank_injected",
            "changed_layout",
            "all_controlled",
        ):
            for mode in ("health", "confirmed"):
                subset = [
                    r
                    for r in records
                    if r["mode"] == mode
                    and (stratum == "all_controlled" or group(r["case"]) == stratum)
                ]
                admitted = [r for r in subset if r["at_cut"] != "-"]
                rejected = sum(r["hooks"].split("|").count("400") for r in admitted)
                partial = sum(
                    r["hooks"].startswith("400") and int(r["first_resumes"]) > 0
                    for r in admitted
                )
                w.writerow(
                    [
                        engine,
                        stratum,
                        mode,
                        len(subset),
                        len(admitted),
                        sum(r["at_cut"] != "prepared" for r in admitted),
                        rejected,
                        partial,
                        sum(r["ready"] == "200" for r in subset),
                    ]
                )
    return out.getvalue()


def phases():
    # Conditional timing exercise only. Preparation succeeds after a fixed
    # gap. Phase is a grid of possible offsets, not a frequency distribution.
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        "gap_ms grant_to_freeze_ms phases health_early_freeze twice_early_freeze confirmed_early_freeze mean_extra_wait_ms".split()
    )
    for gap in (0, 5, 50, 250, 1000, 1250, 2000, 5000):
        for delay in (0, 25, 100, 500):
            totals = [0, 0, 0, 0]
            for first in range(1000):
                next_safe = first
                while next_safe < gap:
                    next_safe += 1000
                for j, decision in enumerate((first, first + 1000, next_safe)):
                    totals[j] += int(decision + delay < gap)
                totals[3] += next_safe - first
            w.writerow([gap, delay, 1000, *totals[:3], totals[3] // 1000])
    return out.getvalue()


def check():
    original = rows("handoff.csv")
    fixed = rows("restore-patch.csv")
    assert len(original) == len(fixed) == 18
    differences = [(a, b) for a, b in zip(original, fixed) if a != b]
    assert len(differences) == 1
    a, b = differences[0]
    assert a["case"] == b["case"] == "dp_lag" and a["mode"] == b["mode"] == "health"
    assert {k for k in a if a[k] != b[k]} == {"after_first", "first_resumes"}
    assert a["first_resumes"] == "1" and b["first_resumes"] == "0"
    assert all(r["unsigned"] == "401" for r in rows("observations.csv"))
    assert len(rows("observations.csv")) == 27
    assert all(
        int(r["manual_exit"]) == int(r["state"] != "prepared")
        for r in rows("observations.csv")
    )
    for a, b in zip(original[::2], original[1::2]):
        assert (a["recipe"], a["case"], a["ready"]) == (
            b["recipe"],
            b["case"],
            b["ready"],
        )
        assert b["at_cut"] in ("prepared", "-")
    for name, data in (("pairs.csv", paired()), ("sensitivity.csv", phases())):
        if sys.argv[1:] == ["--write"]:
            (E / name).write_text(data)
        elif data != (E / name).read_text():
            raise ValueError("Changed result for " + name)
    print("Paired outcomes and timing grid verified")


if __name__ == "__main__":
    check()
