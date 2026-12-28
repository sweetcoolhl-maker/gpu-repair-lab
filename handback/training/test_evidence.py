"""Regression checks for evidence validation. Requires no PyTorch installation."""
from pathlib import Path
import copy
import json
import unittest

if __package__:
    from .verify_training import validate
else:
    from verify_training import validate


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).with_name("trials.jsonl")
        cls.samples = {}
        for line in data.read_text().splitlines():
            row = json.loads(line)
            if row["world"] == 4 and row["repeat"] == 0:
                cls.samples[row["scenario"], row["policy"]] = row

    def sample(self, scenario, policy="local"):
        row = copy.deepcopy(self.samples[scenario, policy])
        validate(row)
        return row

    def test_no_partial_step(self):
        row = self.sample("veto")
        row["ranks"][0]["step"] = True
        with self.assertRaises(AssertionError):
            validate(row)

    def test_cannot_drop_all_work_on_the_veto_path(self):
        row = self.sample("veto")
        row["ranks"][-1]["backward"] = False
        with self.assertRaises(AssertionError):
            validate(row)

    def test_no_hidden_write_on_failure(self):
        row = self.sample("denied")
        row["slot_sha256"][0] = row["updated_sha256"]
        with self.assertRaises(AssertionError):
            validate(row)

    def test_report_cannot_replace_the_lock(self):
        row = self.sample("residual")
        row["ranks"][-1]["reason"] = "ok"
        with self.assertRaises(AssertionError):
            validate(row)

    def test_no_release_oracle(self):
        row = self.sample("lost")
        row["ranks"][-1]["lock_at"] = row["ranks"][-1]["release_at"] + 1
        with self.assertRaises(AssertionError):
            validate(row)

    def test_all_clear_cannot_reserve_early(self):
        row = self.sample("restore_late", "prefetch")
        first = row["ranks"][0]
        first["lock_at"] = first["release_at"]
        with self.assertRaises(AssertionError):
            validate(row)

    def test_no_fabricated_first_step(self):
        row = self.sample("restore_equal")
        row["first_step_ms"] = 0
        with self.assertRaises(AssertionError):
            validate(row)


if __name__ == "__main__":
    unittest.main()
