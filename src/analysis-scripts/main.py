"""Run the paired-taVNS analysis pipeline in dependency order."""

import argparse
import subprocess
import sys
from pathlib import Path


ANALYSIS_DIR = Path(__file__).resolve().parent
PIPELINE_STAGES = (
	("preprocess timeseries", ANALYSIS_DIR / "preprocess-timeseries.py"),
	("epoch events", ANALYSIS_DIR / "epoch_by_events.py"),
	("export trial table", ANALYSIS_DIR / "export_trial_table.py"),
)


def _common_stage_args(args):
	"""Build arguments shared by every pipeline stage."""
	stage_args = [
		"--data-dir", args.data_dir,
		"--output-dir", args.output_dir,
		"--start-date", str(args.start_date),
		"--end-date", str(args.end_date),
	]
	if args.subject:
		stage_args.extend(["--subject", args.subject])
	if args.dry_run:
		stage_args.append("--dry-run")
	return stage_args


def _run_stage(label, script_path, stage_args):
	"""Run one analysis script and raise if it does not complete successfully."""
	command = [sys.executable, str(script_path), *stage_args]
	print(f"\n=== {label} ===")
	subprocess.run(command, cwd=ANALYSIS_DIR, check=True)


def main():
	parser = argparse.ArgumentParser(
		description="Run preprocessing, event epoching, and trial-table export in order"
	)
	parser.add_argument(
		"--data-dir",
		default=r"/Users/elise/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/Desktop/paired-tavns-analysis/Data",
		help="Top-level data directory",
	)
	parser.add_argument(
		"--output-dir",
		default=r"/Users/elise/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/Desktop/paired-tavns-analysis/analyzed-data",
		help="Root directory for analysis outputs",
	)
	parser.add_argument("--start-date", type=int, default=20250701)
	parser.add_argument("--end-date", type=int, default=99991231)
	parser.add_argument("--subject", help="Only process this subject folder")
	parser.add_argument("--dry-run", action="store_true")
	parser.add_argument("--force", action="store_true", help="Reprocess existing timeseries outputs")
	parser.add_argument("--review-gui", action="store_true", help="Review each preprocessed block interactively")
	parser.add_argument("--align-event-label", default="fixation_start")
	parser.add_argument(
		"--baseline-correct-method",
		choices=["zscore", "delta", "percent_change", "none"],
		default="percent_change",
	)
	parser.add_argument("--skip-individual-plots", action="store_true")
	args = parser.parse_args()

	common_args = _common_stage_args(args)

	preprocess_args = [*common_args]
	if args.force:
		preprocess_args.append("--force")
	if args.review_gui:
		preprocess_args.append("--review-gui")
	if args.align_event_label != "fixation_start":
		preprocess_args.extend(["--align-event-label", args.align_event_label])

	epoch_args = [
		*common_args,
		"--baseline-correct-method", args.baseline_correct_method,
	]
	if args.skip_individual_plots:
		epoch_args.append("--skip-individual-plots")

	export_args = common_args

	for (label, script_path), stage_args in zip(
		PIPELINE_STAGES,
		(preprocess_args, epoch_args, export_args),
	):
		_run_stage(label, script_path, stage_args)

	print("\nAnalysis pipeline completed successfully.")


if __name__ == "__main__":
	main()
