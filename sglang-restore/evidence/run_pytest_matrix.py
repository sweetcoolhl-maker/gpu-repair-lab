"""Check three intact SGLang source trees with the official checkpoint tests."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
TEST = "test/registered/unit/managers/test_scheduler_checkpoint_manager.py"
CASE = re.compile(r"::TestCheckpointManager::(test_\w+) (PASSED|FAILED)")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(archive, patch):
    matrix = json.loads((HERE / "matrix.json").read_text())
    if digest(archive) != matrix["archive_sha256"] or digest(patch) != matrix["patch_sha256"]:
        raise ValueError("Archive or patch differs from the recorded input")
    full = patch.read_bytes()
    split = full.index(b"diff --git a/test/")
    for variant, expected in matrix["variants"].items():
        with tempfile.TemporaryDirectory() as temp:
            with tarfile.open(archive) as source:
                source.extractall(temp, filter="data")
            root = Path(temp) / ("sglang-" + matrix["upstream"])
            if variant != "main":
                diff = full[split:] if variant == "tests-only" else full
                subprocess.run(["patch", "-p1"], cwd=root, input=diff, check=True)
            for name, want in expected["sha256"].items():
                if digest(root / name) != want:
                    raise ValueError(f"Unexpected {variant} content for {name}")
            env = dict(os.environ, PYTHONPATH=str(root / "python"), PYTHONDONTWRITEBYTECODE="1",
                       SGLANG_USE_CPU_ENGINE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1")
            run = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-v", TEST],
                cwd=root, env=env, capture_output=True, text=True, timeout=120,
            )
            tests = dict(CASE.findall(run.stdout))
            recorded = dict(CASE.findall((HERE / f"{variant}.txt").read_text()))
            if run.returncode != expected["exit"] or tests != recorded:
                print(run.stdout, run.stderr, file=sys.stderr)
                raise RuntimeError(f"Unexpected {variant} outcome")
            print(variant, len(tests), "tests", len(expected["failed"]), "failed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("patch", type=Path)
    args = parser.parse_args()
    main(args.archive, args.patch)
