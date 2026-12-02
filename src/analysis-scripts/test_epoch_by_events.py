"""Synthetic checks for event-locked pupil epochs and baseline exports."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

MODULE = Path(__file__).with_name("epoch_by_events.py")
if not MODULE.exists():
    MODULE = Path("/tmp/epoch_by_events_updated.py")
spec = importlib.util.spec_from_file_location("epochs", MODULE)
epochs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(epochs)


def fixture():
    t = np.arange(1000) / 200
    y = np.full(1000, 4.0)
    y[400:800] = 5
    data = pd.DataFrame({"Timestamps": t, "pupilDiameter": y,
                         "IBI": np.nan, "Event": None})
    data.loc[400, "Event"] = "cue_congruent"
    data.loc[500, "Event"] = "response_correct"
    events = pd.DataFrame({"trial": [1]}, index=[400])
    return data, events


def run_epoch(data, events, **kwargs):
    return epochs.epoch_by_event(data, "cue_congruent_correct", events,
                                pre_event_dur=1, post_event_dur=2,
                                signals=["pupilDiameter"], **kwargs)


class EpochTests(unittest.TestCase):
    def test_delta_and_saved_parameters(self):
        data, events = fixture()
        ts, features = run_epoch(data, events)
        row = features.iloc[0]
        self.assertTrue(row.trial_valid)
        self.assertEqual(row.baseline_mean, 4)
        self.assertEqual(row.baseline_std, 0)
        self.assertEqual(row.baseline_n_samples, 200)
        self.assertEqual(row.baseline_n_valid, 200)
        self.assertEqual(row.baseline_start_sec, -1)
        self.assertEqual(row.baseline_end_sec, 0)
        self.assertEqual(row.raw_mean, 5)
        self.assertEqual(row.corrected_mean, 1)
        self.assertEqual(row.rt, 0.5)
        np.testing.assert_allclose(ts.loc[ts.time < 0, "value_corrected"], 0)
        self.assertEqual(len(ts), 600)
        self.assertEqual(ts.time.min(), -1)
        self.assertAlmostEqual(ts.time.max(), 1.995)

    def test_zscore_uses_block_statistics_with_trial_baseline_subtraction(self):
        ts, features = run_epoch(*fixture(), baseline_method="zscore")
        row = features.iloc[0]
        self.assertTrue(row.baseline_valid)
        self.assertGreater(row.block_zscore_std, 0)
        self.assertAlmostEqual(row.baseline_mean, (4 - row.block_zscore_mean) / row.block_zscore_std)
        self.assertAlmostEqual(ts.loc[ts.time < 0, "value_corrected"].mean(), 0)
        self.assertTrue(ts.value_raw.notna().all())

    def test_zscore_and_percent_change(self):
        data, events = fixture()
        data.loc[200:399, "pupilDiameter"] = np.tile([3., 5.], 100)
        ts, f = run_epoch(data, events, baseline_method="zscore")
        expected_std = data.pupilDiameter.std(ddof=0)
        self.assertAlmostEqual(f.iloc[0].baseline_std, expected_std)
        self.assertAlmostEqual(f.iloc[0].block_zscore_std, expected_std)
        self.assertAlmostEqual(f.iloc[0].corrected_mean, (5 - 4) / expected_std)
        ts, f = run_epoch(*fixture(), baseline_method="percent_change")
        self.assertAlmostEqual(f.iloc[0].corrected_mean, 25)

    def test_zero_mean_percent_change_is_invalid(self):
        data, events = fixture()
        data.loc[200:399, "pupilDiameter"] = 0
        ts, f = run_epoch(data, events, baseline_method="percent_change")
        self.assertFalse(f.iloc[0].trial_valid)
        self.assertTrue(ts.value_corrected.isna().all())

    def test_custom_baseline(self):
        data, events = fixture()
        data.loc[200:299, "pupilDiameter"] = 3
        ts, f = run_epoch(data, events, baseline_start=-0.5, baseline_end=-0.1)
        self.assertEqual(f.iloc[0].baseline_n_samples, 80)
        self.assertEqual(f.iloc[0].baseline_mean, 4)

    def test_missingness_is_signal_specific_and_auditable(self):
        data, events = fixture()
        data.loc[450, "pupilDiameter"] = np.nan
        ts, f = run_epoch(data, events)
        self.assertFalse(f.iloc[0].trial_valid)
        self.assertEqual(f.iloc[0].rejection_reason, "epoch_missingness")
        self.assertEqual(ts.value_raw.isna().sum(), 1)
        self.assertTrue(ts.value.isna().all())
        ts, f = run_epoch(data, events, max_missing_fraction=0.01)
        self.assertTrue(f.iloc[0].trial_valid)
        self.assertEqual(ts.value.isna().sum(), 0)
        self.assertEqual(ts.value_original.isna().sum(), 1)
        self.assertEqual(f.iloc[0].interpolated_n_samples, 1)
        self.assertAlmostEqual(f.iloc[0].epoch_missing_fraction, 1 / 600)
        self.assertEqual(f.iloc[0].epoch_missing_fraction_after_interpolation, 0)

    def test_missing_baseline_threshold_and_none(self):
        data, events = fixture()
        data.loc[200:299, "pupilDiameter"] = np.nan
        ts, f = run_epoch(data, events, max_missing_fraction=0.5,
                          max_baseline_missing_fraction=0.5)
        self.assertTrue(f.iloc[0].trial_valid)
        self.assertEqual(f.iloc[0].baseline_n_valid, 100)
        data.loc[200:399, "pupilDiameter"] = np.nan
        ts, f = run_epoch(data, events, baseline_method="none",
                          max_missing_fraction=0.5)
        self.assertTrue(f.iloc[0].trial_valid)
        np.testing.assert_allclose(ts.value_raw, ts.value_corrected, equal_nan=True)

    def test_rejected_trial_is_not_interpolated(self):
        data, events = fixture()
        data.loc[450:470, "pupilDiameter"] = np.nan
        ts, f = run_epoch(data, events, max_missing_fraction=0.01)
        self.assertFalse(f.iloc[0].trial_valid)
        self.assertFalse(f.iloc[0].interpolation_eligible)
        self.assertEqual(f.iloc[0].interpolated_n_samples, 0)
        self.assertEqual(ts.value_raw.isna().sum(), 21)

    def test_baseline_rejection_precedes_interpolation(self):
        data, events = fixture()
        data.loc[250, "pupilDiameter"] = np.nan
        ts, f = run_epoch(data, events, max_missing_fraction=0.1,
                          max_baseline_missing_fraction=0.0)
        self.assertFalse(f.iloc[0].trial_valid)
        self.assertEqual(f.iloc[0].interpolated_n_samples, 0)

    def test_baseline_statistics_use_interpolated_samples(self):
        data, events = fixture()
        data.loc[200:399, "pupilDiameter"] = np.arange(200) / 200 + 3
        expected = data.loc[200:399, "pupilDiameter"].mean()
        data.loc[220:239, "pupilDiameter"] = np.nan
        ts, f = run_epoch(data, events, max_missing_fraction=0.2,
                          max_baseline_missing_fraction=0.2)
        self.assertTrue(f.iloc[0].trial_valid)
        self.assertAlmostEqual(f.iloc[0].baseline_mean, expected)
        self.assertEqual(f.iloc[0].baseline_n_valid, 180)
        self.assertEqual(f.iloc[0].baseline_n_valid_after_interpolation, 200)
        self.assertAlmostEqual(ts.loc[ts.time < 0, "value_corrected"].mean(), 0)
        self.assertEqual(f.iloc[0].interpolated_n_samples, 20)

    def test_edge_gaps_are_not_extrapolated(self):
        data, events = fixture()
        data.loc[200:209, "pupilDiameter"] = np.nan
        data.loc[450, "pupilDiameter"] = np.nan
        ts, f = run_epoch(data, events, max_missing_fraction=0.2,
                          max_baseline_missing_fraction=0.2)
        self.assertTrue(f.iloc[0].trial_valid)
        self.assertEqual(f.iloc[0].interpolated_n_samples, 1)
        self.assertTrue(ts.value_raw.iloc[:10].isna().all())
        self.assertEqual(ts.value_original.isna().sum(), 11)

    def test_plrt_coincident_events_are_separate(self):
        data = pd.DataFrame({"Event": [
            None, "stim_on|flash_start", None, "flash_start",
            "flash_start|stim_on", "flash_start|flash_start"]})
        events = epochs.prepare_block_events(data, "PLRT")
        self.assertFalse(events.event.str.contains("|", regex=False).any())
        flash = events[events.event == "flash_start"]
        self.assertEqual(flash.index.tolist(), [1, 3, 4, 5])
        self.assertEqual(flash.trial.tolist(), [1, 2, 3, 4])
        stim = events[events.event == "stim_on"]
        self.assertEqual(stim.index.tolist(), [1, 4])
        self.assertEqual(stim.trial.tolist(), [1, 2])

    def test_plrt_split_markers_keep_epoch_alignment(self):
        data, _ = fixture()
        data.loc[400, "Event"] = "stim_on|flash_start"
        events = epochs.prepare_block_events(data, "PLRT")
        for event in ("stim_on", "flash_start"):
            ts, features = epochs.epoch_by_event(
                data, event, events[events.event == event],
                pre_event_dur=0.5, post_event_dur=2,
                signals=["pupilDiameter"])
            self.assertEqual(features.iloc[0].event_sample_index, 400)
            self.assertEqual(features.iloc[0].event_time_sec, 2)
            self.assertEqual(features.iloc[0].event, event)
            self.assertEqual(ts.loc[ts.time == 0, "value_original"].iloc[0], 5)

    def test_plrt_whitespace_and_short_labels(self):
        data = pd.DataFrame({"Event": [" stim | flash ", "", None]})
        events = epochs.prepare_block_events(data, "PLRT")
        self.assertEqual(events.event.tolist(), ["stim", "flash"])
        self.assertEqual(events.index.tolist(), [0, 0])

    def test_baseline_can_extend_after_event_without_shifting_time(self):
        data, events = fixture()
        ts, f = run_epoch(data, events, baseline_start=-0.2, baseline_end=0.05)
        row = f.iloc[0]
        self.assertEqual(row.baseline_n_samples, 50)
        self.assertAlmostEqual(row.baseline_mean, (40 * 4 + 10 * 5) / 50)
        self.assertEqual(row.baseline_end_sec, 0.05)
        event_sample = ts.loc[ts.time == 0].iloc[0]
        self.assertEqual(event_sample.value_original, 5)
        self.assertAlmostEqual(event_sample.value_corrected, 0.8)
        self.assertEqual(row.event_time_sec, 2)
        baseline = ts[(ts.time >= -0.2) & (ts.time < 0.05)]
        self.assertAlmostEqual(baseline.value_corrected.mean(), 0)
        with self.assertRaises(ValueError):
            run_epoch(data, events, baseline_end=2.01)

    def test_epoch_at_final_boundary(self):
        data, events = fixture()
        ts, f = run_epoch(data.iloc[:800], events)
        self.assertEqual(len(ts), 600)

    def test_auc_does_not_bridge_missing_samples(self):
        result = epochs._compute_trace_summary(
            [0, 1, 2, 3, 4], [1, 1, np.nan, 1, 1])
        self.assertEqual(result["auc"], 2)

    def test_response_not_borrowed_from_next_trial(self):
        data, events = fixture()
        data.loc[500, "Event"] = None
        data.loc[550, "Event"] = "cue_incongruent"
        data.loc[600, "Event"] = "response_correct"
        _, f = run_epoch(data, events)
        self.assertTrue(np.isnan(f.iloc[0].rt))

    def test_bad_window_and_timeline(self):
        with self.assertRaises(ValueError):
            run_epoch(*fixture(), baseline_start=-2)
        data, events = fixture()
        data.loc[100, "Timestamps"] += 0.002
        with self.assertRaises(ValueError):
            run_epoch(data, events)

    def test_plot_and_csv_roundtrip(self):
        ts, f = run_epoch(*fixture())
        with tempfile.TemporaryDirectory() as d:
            plots = epochs.plot_trial_baseline_comparison(ts, d)
            self.assertEqual(len(plots), 1)
            self.assertGreater(plots[0].stat().st_size, 1000)
            path = Path(d) / "trial_features.csv"
            f.to_csv(path, index=False)
            restored = pd.read_csv(path)
            self.assertEqual(restored.iloc[0].baseline_method, "delta")
            self.assertEqual(restored.iloc[0].baseline_n_samples, 200)


if __name__ == "__main__":
    unittest.main()
