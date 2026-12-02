"""Synthetic regression checks; run with python test_mathot_blinks_detection.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from mathot_blinks_detection import detect_blinks


def typical_blink():
    return np.r_[np.full(10, 4.0), [3, 2, 1, 0, 0, 1, 2, 3, 4, 4],
                 np.full(10, 4.0)]


class BlinkDetectionTests(unittest.TestCase):
    def test_sequence_and_margin_indices(self):
        result = detect_blinks(typical_blink(), 200)
        np.testing.assert_array_equal(result["unpadded_onset"], [10])
        np.testing.assert_array_equal(result["reversal"], [15])
        np.testing.assert_array_equal(result["unpadded_offset"], [19])
        np.testing.assert_array_equal(result["blink_onset"], [8])
        np.testing.assert_array_equal(result["blink_offset"], [22])
        self.assertEqual(np.flatnonzero(result["blink_mask"]).tolist(), list(range(8, 22)))
        self.assertTrue(result["qa"]["warnings"])  # 3-tap Hann is an identity.

    def test_constant_and_empty(self):
        for data in ([], [4], np.full(100, 4.0)):
            result = detect_blinks(data, 200)
            self.assertEqual(result["blink_onset"].size, 0)
            self.assertEqual(result["incomplete_candidates"], [])
            self.assertFalse(result["blink_mask"].any())

    def test_no_input_mutation(self):
        original = typical_blink()
        snapshot = original.copy()
        detect_blinks(original, 200)
        np.testing.assert_array_equal(original, snapshot)

    def test_incomplete_sequences(self):
        no_reversal = detect_blinks([4, 3, 2, 1, 0], 200, smoothing_ms=0)
        no_offset = detect_blinks([4, 3, 2, 1, 2, 3, 4], 200, smoothing_ms=0)
        for result, reason in ((no_reversal, "no_reversal"), (no_offset, "no_offset")):
            self.assertFalse(result["blink_mask"].any())
            self.assertEqual(result["incomplete_candidates"][0]["reason"], reason)

    def test_missing_data_cannot_join_a_sequence(self):
        result = detect_blinks([4, 3, 2, np.nan, 1, 2, 3, 3], 200, smoothing_ms=0)
        self.assertFalse(result["blink_mask"].any())
        self.assertTrue(result["invalid_mask"][3])
        self.assertTrue(np.isnan(result["velocity"][3]))
        for value in (np.nan, np.inf):
            all_missing = detect_blinks([value] * 4, 200)
            self.assertTrue(all_missing["invalid_mask"].all())
            self.assertFalse(all_missing["blink_mask"].any())

    def test_margin_clipping_and_missing_boundaries(self):
        result = detect_blinks([np.nan, 4, 2, 0, 2, 4, 4, np.nan], 200,
                               smoothing_ms=0, margin_ms=100)
        np.testing.assert_array_equal(result["blink_onset"], [1])
        np.testing.assert_array_equal(result["blink_offset"], [7])
        self.assertFalse((result["blink_mask"] & result["invalid_mask"]).any())

    def test_strict_thresholds_and_required_order(self):
        # +/-200 units/s exactly does not cross strict +/-200 thresholds.
        result = detect_blinks([4, 3, 2, 3, 4, 4], 200, smoothing_ms=0,
                               onset_threshold=-200, reversal_threshold=200)
        self.assertFalse(result["blink_mask"].any())
        # Opening before closing is not a complete blink.
        result = detect_blinks([1, 2, 3, 3, 2, 1], 200, smoothing_ms=0)
        self.assertFalse(result["blink_mask"].any())

    def test_two_blinks_are_not_merged_by_gap(self):
        result = detect_blinks(np.tile(typical_blink(), 2), 200)
        self.assertEqual(result["qa"]["n_blinks"], 2)

    def test_velocity_has_per_second_units(self):
        for fs in (100, 200, 1000):
            data = 4 + 2 * np.arange(fs) / fs
            result = detect_blinks(data, fs, smoothing_ms=0)
            np.testing.assert_allclose(result["velocity"][1:], 2, atol=1e-10)
            self.assertEqual(result["qa"]["n_blinks"], 0)

    def test_hann_smoothing_and_constant_edges(self):
        result = detect_blinks(np.full(100, 4.0), 1000)
        np.testing.assert_allclose(result["smoothed"], 4)
        self.assertEqual(result["qa"]["hann_window_samples"], 11)
        impulse = np.zeros(100)
        impulse[50] = 1
        smooth = detect_blinks(impulse, 1000)["smoothed"]
        self.assertLess(smooth[50], 1)
        self.assertAlmostEqual(smooth.sum(), 1)

    def test_invalid_parameters(self):
        for kwargs in ({"sampling_freq": 0}, {"sampling_freq": np.nan},
                       {"sampling_freq": 200, "margin_ms": -1},
                       {"sampling_freq": 200, "onset_threshold": 1},
                       {"sampling_freq": 200, "reversal_threshold": -1}):
            with self.assertRaises(ValueError):
                detect_blinks([4, 3], **kwargs)
        with self.assertRaises(ValueError):
            detect_blinks([[4, 3]], 200)

    def test_cli_outputs_and_refuses_irregular_time_and_overwrite(self):
        import pandas as pd
        script = Path(__file__).with_name("mathot_blinks_detection.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, prefix = root / "pupil.csv", root / "out"
            frame = pd.DataFrame({"Timestamp": np.arange(30) / 200,
                                  "pupilDiameter": typical_blink()})
            frame.to_csv(source, index=False)
            command = [sys.executable, "-B", str(script), str(source),
                       "--output-prefix", str(prefix)]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads((root / "out_qa.json").read_text())
            self.assertEqual(report["n_blinks"], 1)
            events = pd.read_csv(root / "out_blinks.csv")
            self.assertEqual(events.loc[0, "offset_index_exclusive"], 22)
            self.assertAlmostEqual(events.loc[0, "duration_sec"], 0.07)
            diagnostics = pd.read_csv(root / "out_diagnostics.csv")
            self.assertEqual(diagnostics["pupil_blink_masked"].isna().sum(), 14)
            again = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("already exists", again.stderr)
            frame.loc[10, "Timestamp"] += 0.001
            frame.to_csv(source, index=False)
            irregular = subprocess.run(command + ["--overwrite"],
                                       capture_output=True, text=True)
            self.assertNotEqual(irregular.returncode, 0)
            self.assertIn("uniformly sampled", irregular.stderr)


if __name__ == "__main__":
    unittest.main()
