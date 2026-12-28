"""Reject inconsistent records from the offline end-to-end handback check."""
import copy
import json
from pathlib import Path
import unittest

from handback.training.bridge import audit, validate


class ChainChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().with_name("bridge.jsonl")
        rows = (json.loads(line) for line in cls.path.read_text().splitlines())
        cls.samples = {row["scenario"]: row for row in rows
                       if row["world"] == 4 and row["policy"] == "local" and row["repeat"] == 0}

    def test_matrix(self):
        audit(self.path, 5)

    def test_detect_tampering(self):
        for case, field, value in [
            ("restore_equal", "drained_at", 0),
            ("restore_equal", "actual_unlock_at", 10**15),
            ("restore_late", "lock_at", 0),
            ("restore_late", "optimizer_start_at", 0),
            ("lost", "receipt_epoch", 1),
            ("stale", "receipt_epoch", self.samples["stale"]["epoch"]),
            ("residual", "reason", "ok"),
            ("veto", "optimizer_end_at", 1),
        ]:
            with self.subTest(case=case, field=field):
                row = copy.deepcopy(self.samples[case])
                row["ranks"][-1][field] = value
                with self.assertRaises(AssertionError):
                    validate(row)


if __name__ == "__main__":
    unittest.main()
