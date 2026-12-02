import json
import os
import tempfile
import unittest

from condition_assignment import (
    SCWT_CONDITIONS,
    SCWT_ORDERS,
    SCWT_ASSIGNMENTS_FILENAME,
    assign_scwt_order,
)


class AssignSCWTOrderTests(unittest.TestCase):
    def test_orders_are_balanced_and_assignments_persist_by_participant(self):
        with tempfile.TemporaryDirectory() as data_dir:
            assigned = [assign_scwt_order(data_dir, f"participant-{index}") for index in range(12)]
            self.assertEqual(sorted(assigned[:6]), sorted(list(order) for order in SCWT_ORDERS))
            self.assertEqual(assigned[0], assign_scwt_order(data_dir, "participant-0"))
            self.assertEqual(set(assigned[0]), set(SCWT_CONDITIONS))
            self.assertEqual(len(assigned[0]), 3)

            registry_path = os.path.join(data_dir, SCWT_ASSIGNMENTS_FILENAME)
            with open(registry_path, encoding="utf-8") as registry_file:
                registry = json.load(registry_file)
            self.assertEqual(len(registry["assignments"]), 12)

    def test_invalid_saved_order_is_reported(self):
        with tempfile.TemporaryDirectory() as data_dir:
            registry_path = os.path.join(data_dir, SCWT_ASSIGNMENTS_FILENAME)
            with open(registry_path, "w", encoding="utf-8") as registry_file:
                json.dump({"assignments": {"participant-1": ["sham"]}}, registry_file)

            with self.assertRaises(ValueError):
                assign_scwt_order(data_dir, "participant-2")


if __name__ == "__main__":
    unittest.main()
