#!/usr/bin/env python3
"""Mathot-style blink detection, without pupil-size reconstruction.

Reference: Sebastiaan Mathot, "A simple way to reconstruct pupil size during
eye blinks", supplied manuscript, pp. 1-2 (Blink detection).

Algorithm: Hann smoothing -> negative velocity threshold -> positive reversal
threshold -> velocity <= 0 -> temporal margins.

Adaptations for this project:
* Velocity is diameter units/SECOND (mm/s for millimeter input), computed as
  first differences * sampling_freq. +/-5 mm/s are PROVISIONAL defaults, not a
  conversion of the manuscript's tracker-specific arbitrary-unit thresholds.
* The 11-ms window is rounded UP to an odd number of samples. At 200 Hz this
  gives three Hann taps [0, 1, 0], i.e. no effective smoothing; a warning records
  this. Set smoothing_ms explicitly after inspecting the diagnostic plot.
* NaN/inf samples split the recording into finite segments. They are reported
  separately, never interpolated or converted to zero. Zero-valued samples are
  retained as possible pupil loss. Incomplete onset/reversal sequences are
  reported but are not labeled as completed blinks.
* Outputs use [onset, offset) indices, suitable for array[onset:offset] masking.
  Margins are rounded up to samples and clipped to the finite segment. The
  offset includes the sample where velocity returns to <=0.
* Input must already be uniformly sampled. No interpolation, low-pass filtering,
  200-ms blink merging, or spline reconstruction is performed here.

Drop-in API (current preprocessing file is not changed):
    from mathot_blinks_detection import detect_blinks
    blinks = detect_blinks(pupil_diameter_mm, sampling_freq=200)

Standalone example:
    python mathot_blinks_detection.py block_pupil.csv \
        --pupil-columns channel_3 channel_10 --sampling-freq 200 \
        --output-prefix /tmp/block_mathot --plot

The CLI requires a uniform timeline, and writes *_blinks.csv,
*_diagnostics.csv, *_qa.json, and optionally *_diagnostics.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def _finite_runs(valid):
    transitions = np.diff(np.r_[False, valid, False].astype(int))
    return zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))


def detect_blinks(pupil_size, sampling_freq, *, smoothing_ms=11.0,
                  onset_threshold=-5.0, reversal_threshold=5.0, margin_ms=10.0):
    """Detect complete onset -> reversal -> offset sequences without mutation.

    Returns blink_onset/blink_offset integer arrays (padded, stop-exclusive),
    unpadded_onset/reversal/unpadded_offset arrays (landmark sample indices),
    blink_mask, invalid_mask, smoothed, velocity, incomplete_candidates, and qa.
    Overlapping padded intervals remain separate events; blink_mask is their
    union. Missing input is NOT included in blink_mask; combine the masks when
    constructing an artifact/missing-data mask.
    """
    values = np.array(pupil_size, dtype=float, copy=True)
    if values.ndim != 1:
        raise ValueError("pupil_size must be a one-dimensional array")
    parameters = [sampling_freq, smoothing_ms, onset_threshold,
                  reversal_threshold, margin_ms]
    if not np.all(np.isfinite(parameters)):
        raise ValueError("All parameters must be finite")
    if sampling_freq <= 0 or smoothing_ms < 0 or margin_ms < 0:
        raise ValueError("sampling_freq must be positive; windows must be nonnegative")
    if onset_threshold >= 0 or reversal_threshold <= 0:
        raise ValueError("Require onset_threshold < 0 < reversal_threshold")

    window = max(1, int(np.ceil(smoothing_ms * sampling_freq / 1000)))
    if window % 2 == 0:
        window += 1
    kernel = np.hanning(window) if window > 1 else np.ones(1)
    kernel /= kernel.sum()
    padding = int(np.ceil(margin_ms * sampling_freq / 1000))
    valid = np.isfinite(values)
    smoothed = np.full(values.size, np.nan)
    velocity = np.full(values.size, np.nan)
    blink_mask = np.zeros(values.size, dtype=bool)
    onsets, reversals, offsets, padded_onsets, padded_offsets = [], [], [], [], []
    incomplete = []

    for start, stop in _finite_runs(valid):
        segment = values[start:stop]
        # Constant edge extension avoids convolution-induced edge dips.
        half = window // 2
        smooth_segment = np.convolve(
            np.pad(segment, (half, half), mode="edge"), kernel, mode="valid"
        )
        smoothed[start:stop] = smooth_segment
        velocity[start] = 0.0
        velocity[start + 1:stop] = np.diff(smooth_segment) * sampling_freq
        onset = reversal = None
        for index in range(start + 1, stop):
            speed = velocity[index]
            if onset is None:
                if speed < onset_threshold:
                    onset = index
            elif reversal is None:
                if speed > reversal_threshold:
                    reversal = index
            elif speed <= 0:
                left = max(start, onset - padding)
                right = min(stop, index + padding + 1)
                onsets.append(onset)
                reversals.append(reversal)
                offsets.append(index)
                padded_onsets.append(left)
                padded_offsets.append(right)
                blink_mask[left:right] = True
                onset = reversal = None
                # A steep new decline can both end the preceding blink and
                # begin a new candidate (relevant to closely spaced blinks).
                if speed < onset_threshold:
                    onset = index
        if onset is not None:
            incomplete.append({
                "onset": int(onset),
                "reversal": None if reversal is None else int(reversal),
                "segment_stop": int(stop),
                "reason": "no_reversal" if reversal is None else "no_offset",
            })

    warnings = []
    if smoothing_ms > 0 and np.count_nonzero(kernel) <= 1:
        warnings.append(
            "Requested Hann window has only one nonzero tap at this sampling "
            "rate and provides no effective smoothing. Inspect diagnostics "
            "before selecting a longer smoothing_ms."
        )
    if (~valid).any():
        warnings.append("Nonfinite samples split detection into separate segments.")
    if incomplete:
        warnings.append("Incomplete blink candidates are reported, not blink-masked.")
    return {
        "blink_onset": np.asarray(padded_onsets, dtype=int),
        "blink_offset": np.asarray(padded_offsets, dtype=int),
        "unpadded_onset": np.asarray(onsets, dtype=int),
        "reversal": np.asarray(reversals, dtype=int),
        "unpadded_offset": np.asarray(offsets, dtype=int),
        "blink_mask": blink_mask,
        "invalid_mask": ~valid,
        "smoothed": smoothed,
        "velocity": velocity,
        "incomplete_candidates": incomplete,
        "qa": {
            "method": "Mathot manuscript velocity sequence; detection only",
            "sampling_freq_hz": float(sampling_freq),
            "velocity_units": "input diameter units/second",
            "smoothing_ms_requested": float(smoothing_ms),
            "hann_window_samples": window,
            "hann_support_span_ms": (window - 1) / sampling_freq * 1000,
            "hann_nonzero_taps": int(np.count_nonzero(kernel)),
            "onset_threshold": float(onset_threshold),
            "reversal_threshold": float(reversal_threshold),
            "margin_ms_requested": float(margin_ms),
            "margin_samples": padding,
            "n_samples": int(values.size),
            "n_blinks": len(onsets),
            "n_incomplete_candidates": len(incomplete),
            "invalid_fraction": float(np.mean(~valid)) if values.size else None,
            "blink_fraction": float(np.mean(blink_mask)) if values.size else None,
            "warnings": warnings,
        },
    }


def main(argv=None):
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--pupil-columns", nargs="+",
                        help="Diameter columns to average; otherwise auto-detect pupil names")
    parser.add_argument("--timestamp-column",
                        help="Time in seconds; auto-detect a timestamp column if omitted")
    parser.add_argument("--sampling-freq", type=float,
                        help="Hz; inferred from timestamps if omitted")
    parser.add_argument("--smoothing-ms", type=float, default=11.0)
    parser.add_argument("--onset-threshold", type=float, default=-5.0,
                        help="Diameter units/s; provisional default -5 mm/s")
    parser.add_argument("--reversal-threshold", type=float, default=5.0)
    parser.add_argument("--margin-ms", type=float, default=10.0)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input_csv)
    df.columns = df.columns.str.strip()
    if df.empty:
        parser.error("Input CSV is empty")
    time_col = args.timestamp_column or next(
        (c for c in df.columns if "timestamp" in c.lower()), None)
    columns = args.pupil_columns
    if columns is None:
        generic = [c for c in df.columns if c.startswith("channel_")]
        columns = (["channel_3", "channel_10"] if len(generic) == 16 else
                   [c for c in df.columns if "pupil" in c.lower()
                    and c != time_col])
    if not columns or any(c not in df.columns for c in columns):
        parser.error("Specify existing diameter columns using --pupil-columns")
    if time_col is not None and time_col not in df.columns:
        parser.error("Timestamp column was not found")
    diameters = df[columns].apply(pd.to_numeric, errors="coerce")
    diameters = diameters.replace([np.inf, -np.inf], np.nan)
    values = diameters.mean(axis=1).to_numpy()
    fs = args.sampling_freq
    if time_col is not None:
        timestamps = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
        if timestamps.size < 2 or not np.all(np.isfinite(timestamps)):
            parser.error("Need at least two finite timestamps")
        steps = np.diff(timestamps)
        if np.any(steps <= 0):
            parser.error("Timestamps must be strictly increasing and unique")
        fs = 1 / np.median(steps) if fs is None else fs
        if not np.isfinite(fs) or fs <= 0:
            parser.error("Sampling frequency must be finite and positive")
        if not np.allclose(steps, 1 / fs, rtol=0.01, atol=1e-6):
            parser.error("Input must be uniformly sampled (1% tolerance); "
                         "resample explicitly before detection")
    else:
        if fs is None or not np.isfinite(fs) or fs <= 0:
            parser.error("Provide timestamps or a finite positive --sampling-freq")
        timestamps = np.arange(values.size) / fs

    result = detect_blinks(
        values, fs, smoothing_ms=args.smoothing_ms,
        onset_threshold=args.onset_threshold,
        reversal_threshold=args.reversal_threshold, margin_ms=args.margin_ms,
    )
    output = {
        "blinks": Path(str(args.output_prefix) + "_blinks.csv"),
        "diagnostics": Path(str(args.output_prefix) + "_diagnostics.csv"),
        "qa": Path(str(args.output_prefix) + "_qa.json"),
    }
    if args.plot:
        output["plot"] = Path(str(args.output_prefix) + "_diagnostics.png")
    if any(p.resolve() == args.input_csv.resolve() for p in output.values()):
        parser.error("Output must not replace the input CSV")
    if not args.overwrite and any(p.exists() for p in output.values()):
        parser.error("Output already exists; choose a new prefix or use --overwrite")

    onset, offset = result["blink_onset"], result["blink_offset"]
    # Exclusive stop time can be one sample beyond the final recorded timestamp.
    stop_times = np.r_[timestamps, timestamps[-1] + 1 / fs][offset]
    events = pd.DataFrame({
        "onset_index": onset, "offset_index_exclusive": offset,
        "onset_time_sec": timestamps[onset], "offset_time_sec_exclusive": stop_times,
        "duration_sec": stop_times - timestamps[onset],
        "unpadded_onset_index": result["unpadded_onset"],
        "reversal_index": result["reversal"],
        "unpadded_offset_index": result["unpadded_offset"],
    })
    masked = values.copy()
    masked[result["blink_mask"] | result["invalid_mask"]] = np.nan
    diagnostics = pd.DataFrame({
        "Timestamp": timestamps, "pupilDiameter": values,
        "pupil_smoothed": result["smoothed"],
        "velocity_units_per_sec": result["velocity"],
        "blink_mask": result["blink_mask"],
        "invalid_mask": result["invalid_mask"],
        "pupil_blink_masked": masked,
    })
    qa = {**result["qa"], "input_csv": str(args.input_csv),
          "pupil_columns": columns,
          "incomplete_candidates": result["incomplete_candidates"]}
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(output["blinks"], index=False)
    diagnostics.to_csv(output["diagnostics"], index=False)
    output["qa"].write_text(json.dumps(qa, indent=2, allow_nan=False) + "\n")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        time = timestamps - timestamps[0]
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        axes[0].plot(time, values, label="Original", lw=0.8)
        axes[0].plot(time, result["smoothed"], label="Hann smoothed", lw=0.8)
        axes[0].set_ylabel("Pupil diameter (input units)")
        axes[1].plot(time, result["velocity"], lw=0.8, label="Velocity")
        axes[1].axhline(args.onset_threshold, color="red", ls="--", label="Onset threshold")
        axes[1].axhline(args.reversal_threshold, color="green", ls="--",
                        label="Reversal threshold")
        axes[1].axhline(0, color="black", lw=0.5)
        for a, b in zip(timestamps[onset], stop_times):
            for ax in axes:
                ax.axvspan(a - timestamps[0], b - timestamps[0], color="gray", alpha=0.25)
        for ax in axes:
            ax.legend(loc="upper right")
        axes[1].set_ylabel("Velocity (input units/s)")
        axes[1].set_xlabel("Time from first sample (s)")
        fig.suptitle("Mathot blink detection: shaded padded intervals")
        fig.tight_layout()
        fig.savefig(output["plot"], dpi=150)
        plt.close(fig)
    print(json.dumps({"n_blinks": result["qa"]["n_blinks"],
                      "warnings": result["qa"]["warnings"],
                      "outputs": {k: str(v) for k, v in output.items()}}, indent=2))


if __name__ == "__main__":
    main()
