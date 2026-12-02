import os
import pandas as pd
import json
import numpy as np
import datetime
import argparse
import sys
import traceback
import warnings


DEMOGRAPHICS_CSV_PATH = "/Users/elise/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/Desktop/paired-tavns-analysis/analyzed-data/TaVNSExecutiveFuncti-ParticipantDemograph_DATA_2026-04-23_1205.csv"


def _normalize_percent_label(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith('%'):
        return text
    try:
        num = float(text)
        if num <= 1.0:
            num *= 100.0
        if float(num).is_integer():
            return f"{int(num)}%"
        return f"{num:.1f}%"
    except Exception:
        return text


def _normalize_frequency_label(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        freq = float(value)
        if freq <= 0:
            return None
        if float(freq).is_integer():
            return f"{int(freq)}Hz"
        return f"{freq:.1f}Hz"
    except Exception:
        return None


def _extract_trial_event_indices(ts_data: pd.DataFrame) -> pd.DataFrame:
    cols = [
        'trial',
        'flash_idx',
        'cue_idx',
        'response_idx'    
        ]
    if 'Event' not in ts_data.columns:
        return pd.DataFrame(columns=cols)

    trials = []
    current = None
    trial_no = 0

    def _start_trial():
        nonlocal trial_no
        trial_no += 1
        return {
            'trial': trial_no,
            'flash_idx': np.nan,
            'cue_idx': np.nan,
            'response_idx': np.nan
        }

    for idx, label in ts_data['Event'].items():
        if pd.isna(label):
            continue

        try:
            idx_int = int(str(idx))
        except Exception:
            continue

        event_label = str(label).strip()
        if not event_label:
            continue

        event_lower = event_label.lower()

        if ('flash_start' not in event_lower and
                'cue' not in event_lower and
                'response' not in event_lower):
            continue

        if 'flash_start' in event_lower:
            if current is not None:
                trials.append(current)
            current = _start_trial()
            current['flash_idx'] = idx_int
            continue

        if 'cue' in event_lower:
            if current is None:
                current = _start_trial()
            elif pd.notna(current['cue_idx']) or pd.notna(current['response_idx']):
                trials.append(current)
                current = _start_trial()

            current['cue_idx'] = idx_int
            continue

        if 'response' in event_lower:
            if current is None:
                current = _start_trial()
            elif pd.notna(current['response_idx']):
                trials.append(current)
                current = _start_trial()

            current['response_idx'] = idx_int

    if current is not None:
        trials.append(current)

    return pd.DataFrame(trials, columns=cols)


def _read_events_only(ts_path: str) -> pd.DataFrame | None:
    """Load only the Event column for trial indexing (fast path)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=pd.errors.DtypeWarning)
            return pd.read_csv(ts_path, usecols=['Event'])
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=['Event'])
    except pd.errors.ParserError as exc:
        print(f"Skipping timeseries parse for {ts_path}: {exc}")
        return None
    except UnicodeDecodeError as exc:
        print(f"Skipping timeseries decode for {ts_path}: {exc}")
        return None
    except ValueError:
        # Event column missing
        return pd.DataFrame(columns=['Event'])


def _safe_name(value):
    text = str(value)
    return ''.join(ch if ch.isalnum() or ch in ['-', '_'] else '_' for ch in text)


def _map_trial_type(value):
    if pd.isna(value):
        return value

    if isinstance(value, bool):
        return 'congruent' if value else 'incongruent'

    text = str(value).strip().lower()
    if text in {'true', '1'}:
        return 'congruent'
    if text in {'false', '0'}:
        return 'incongruent'
    return value


def _normalize_subject_id(value):
    if pd.isna(value):
        return value

    text = str(value).strip()
    if text.upper().startswith('ERC'):
        text = text[3:].strip()

    digits_only = ''.join(ch for ch in text if ch.isdigit())
    return digits_only if digits_only else text


def _normalize_stroop_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}

    if 'stim_word' in df.columns and 'word' not in df.columns:
        rename_map['stim_word'] = 'word'
    if 'stim_color' in df.columns and 'color' not in df.columns:
        rename_map['stim_color'] = 'color'
    if 'trial_type' in df.columns and 'congruent' not in df.columns:
        rename_map['trial_type'] = 'congruent'
    if 'response_side' in df.columns and 'response' not in df.columns:
        rename_map['response_side'] = 'response'

    if rename_map:
        df = df.rename(columns=rename_map)

    if 'response' in df.columns:
        response_clean = df['response'].astype(str).str.strip().str.lower()
        df['response'] = np.where(response_clean.isin(['left', 'right']), response_clean, np.nan)

    return df


def _load_demographics_lookup(csv_path: str) -> pd.DataFrame | None:
    if not csv_path or not os.path.exists(csv_path):
        return None

    try:
        demo_df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"Skipping demographics merge: failed reading {csv_path} ({exc})")
        return None

    if demo_df.empty:
        return None

    candidate_id_cols = ['pid', 'id', 'participant_id', 'participant_ID', 'subject', 'subject_id']
    id_col = next((col for col in candidate_id_cols if col in demo_df.columns), None)
    if id_col is None:
        print(f"Skipping demographics merge: no ID column found in {csv_path}")
        return None

    demo_df = demo_df.copy()
    demo_df['id_key'] = pd.to_numeric(demo_df[id_col], errors='coerce').astype('Int64')
    demo_df = demo_df.dropna(subset=['id_key'])
    if demo_df.empty:
        return None

    demo_df = demo_df.drop_duplicates(subset=['id_key'], keep='last')
    drop_cols = [col for col in [id_col, 'id'] if col in demo_df.columns]
    demo_df = demo_df.drop(columns=drop_cols)
    return demo_df


def main():
    today = datetime.datetime.today().strftime('%Y%m%d')
    
    parser = argparse.ArgumentParser(description='Preprocess timeseries data for paired-taVNS project')
    parser.add_argument('--data-dir', default=r"/Users/elise/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/Desktop/paired-tavns-analysis/Data", help='Top-level data directory')
    parser.add_argument('--output-dir', default=r"/Users/elise/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/Desktop/paired-tavns-analysis/analyzed-data", help='Output directory for processed data')
    parser.add_argument('--start-date', type=int, default=20250701, help='Start session (YYYYMMDD)')
    parser.add_argument('--end-date', type=int, default=np.inf, help='End session (YYYYMMDD)')
    parser.add_argument('--dry-run', action='store_true', help='List blocks that would be processed without writing output')
    parser.add_argument('--subject', help='Optional: only process this subject folder')
    args = parser.parse_args()

    data_dir = args.data_dir
    output_dir = os.path.join(args.output_dir, today)
    start_date = args.start_date
    end_date = args.end_date
    dry_run = args.dry_run
    os.makedirs(output_dir, exist_ok=True)

    demographics_lookup = _load_demographics_lookup(DEMOGRAPHICS_CSV_PATH)

    trials_by_experiment = {}
    for subject in os.listdir(data_dir):
        subject_path = os.path.join(data_dir, subject)
        if not os.path.isdir(subject_path) or subject.startswith("test") or subject.startswith('analyzed'):
            continue
        if args.subject and subject != args.subject:
            continue

        print(f"Processing {subject}...")
        
        for session in os.listdir(subject_path):
            session_path = os.path.join(subject_path, session)
            if not os.path.isdir(session_path) or not (start_date <= int(session) <= end_date):
                continue
            # if (int(session) > 20250919 and int(session) < 20251118) or (int(session) == 20250829) or (int(session) == 20251121):
                # skip buggy sessions
                # continue
            
            for block in os.listdir(session_path):
                block_path = os.path.join(session_path, block)
                if not os.path.isdir(block_path):
                    continue
                print(f"  Processing block {block}...")
                if dry_run:
                    print(f"    DRY RUN: would process {block_path}")
                    continue
                # check for stroop table in block directory
                stroop_trials = None
                stroop_path = os.path.join(block_path, f"{block}_stroopTrials.csv")
                if os.path.exists(stroop_path):
                    try:
                        stroop_trials = pd.read_csv(stroop_path)
                        stroop_trials = _normalize_stroop_columns(stroop_trials)
                        # rename trial column to 'trial' if it exists
                        if 'trial_number' in stroop_trials.columns:
                            stroop_trials.rename(columns={'trial_number': 'trial'}, inplace=True)
                    except pd.errors.EmptyDataError:
                        print(f"Skipping stroop merge for {block}: empty file {stroop_path}")
                        stroop_trials = None
                    except pd.errors.ParserError as e:
                        print(f"Skipping stroop merge for {block}: parse error in {stroop_path} ({e})")
                        stroop_trials = None
                
                try:
                    cfg_path = os.path.join(block_path, f"{block}_config.json")
                    ts_path = os.path.join(block_path, f"{block}_tsData.csv")
                    if not os.path.exists(cfg_path):
                        print(f"Skipping {block_path}: missing config file {cfg_path}")
                        continue
                    if not os.path.exists(ts_path):
                        print(f"Skipping {block_path}: missing timeseries file {ts_path}")
                        continue

                    with open(cfg_path, 'r') as f:
                        block_cfg = json.load(f)
                    ts_data = _read_events_only(ts_path)
                    if ts_data is None:
                        continue
                    if ts_data.empty:
                        print(f"No time series data found in {block_path}")
                        continue
                    
                    experiment_type = block_cfg.get('experiment', '')
                    if experiment_type not in ['PLRT', 'SCWT', 'StroopSquared']:
                        continue

                    event_idx_df = _extract_trial_event_indices(ts_data)

                    if stroop_trials is not None and 'trial' in stroop_trials.columns:
                        stroop_trials = stroop_trials.copy()
                        stroop_trials['trial'] = pd.to_numeric(stroop_trials['trial'], errors='coerce')
                        stroop_trials = stroop_trials.dropna(subset=['trial'])
                        stroop_trials['trial'] = stroop_trials['trial'].astype(int)

                    if event_idx_df.empty and stroop_trials is not None and not stroop_trials.empty:
                        event_idx_df = pd.DataFrame({'trial': pd.unique(stroop_trials['trial'])})

                    if event_idx_df.empty:
                        continue

                    block_table = event_idx_df.copy()
                    if stroop_trials is not None and not stroop_trials.empty:
                        block_table = block_table.merge(stroop_trials, on='trial', how='outer')

                    block_table['id'] = _normalize_subject_id(block_cfg.get('participant_ID', block_cfg.get('ID', subject)))
                    block_table['order'] = block_cfg.get('order')
                    block_table['datetime'] = block_cfg.get('datetime', block)
                    block_table['condition'] = block_cfg.get('condition')
                    block_table['percent_threshold'] = _normalize_percent_label(block_cfg.get('percent_PT'))
                    block_table['frequency'] = _normalize_frequency_label(block_cfg.get('stim_freq', block_cfg.get('stim_f')))
                    block_table['current_mA'] = pd.to_numeric(block_cfg.get('current_mA', block_cfg.get('current_mA_setting')), errors='coerce')
                    block_table['rating'] = pd.to_numeric(block_cfg.get('rating'), errors='coerce')
                    block_table['experiment'] = experiment_type
                    block_table['block'] = block_cfg.get('block_no', block)
                    block_table['path'] = block_path

                    if demographics_lookup is not None:
                        block_table['id_key'] = pd.to_numeric(block_table['id'], errors='coerce').astype('Int64')
                        block_table = block_table.merge(demographics_lookup, on='id_key', how='left')
                        block_table = block_table.drop(columns=['id_key'])

                    preferred_cols = [
                        'id', 'order', 'datetime', 'condition', 'percent_threshold', 'frequency', 'current_mA', 'rating',
                        'experiment', 'block', 'trial', 'path',
                        'flash_idx', 'cue_idx', 'response_idx'
                    ]
                    existing_pref = [c for c in preferred_cols if c in block_table.columns]
                    remaining_cols = [c for c in block_table.columns if c not in existing_pref]
                    block_table = block_table[existing_pref + remaining_cols]

                    if experiment_type == 'PLRT':
                        plrt_drop_cols = [
                            c for c in ['cue_idx', 'response_idx']
                            if c in block_table.columns
                        ]
                        if plrt_drop_cols:
                            block_table = block_table.drop(columns=plrt_drop_cols)
                    elif experiment_type in ['SCWT', 'StroopSquared']:
                        stroop_drop_cols = [
                            c for c in ['flash_idx']
                            if c in block_table.columns
                        ]
                        if stroop_drop_cols:
                            block_table = block_table.drop(columns=stroop_drop_cols)

                    for idx_col in ['trial', 'flash_idx', 'cue_idx', 'response_idx']:
                        if idx_col in block_table.columns:
                            block_table[idx_col] = pd.to_numeric(block_table[idx_col], errors='coerce').astype('Int64')

                    if 'trial_type' in block_table.columns:
                        block_table['trial_type'] = block_table['trial_type'].map(_map_trial_type)

                    exp_name = str(experiment_type).strip() if experiment_type else 'unknown'
                    trials_by_experiment.setdefault(exp_name, []).append(block_table)

                except Exception as e:
                    tb = sys.exc_info()[2]
                    stack = traceback.extract_tb(tb)
                    func_name = stack[-1].name if stack else '<unknown>'
                    line_no = stack[-1].lineno if stack else '<unknown>'
                    print(f"Error processing {block_path}: {e} (line {line_no} in {func_name})")
                    print(traceback.format_exc())
        
    # ----------------------------
    # After main run: export one trial table per experiment
    # ----------------------------
    try:
        if trials_by_experiment:
            exp_trial_dir = os.path.join(output_dir, 'trial_tables')
            os.makedirs(exp_trial_dir, exist_ok=True)
            for exp_name, frames in trials_by_experiment.items():
                if not frames:
                    continue
                trial_table = pd.concat(frames, ignore_index=True)
                trial_table = trial_table[trial_table['condition'] != 'practice'] if 'condition' in trial_table.columns else trial_table
                out_file = os.path.join(exp_trial_dir, f"trial_table_{_safe_name(exp_name)}.csv")
                trial_table.to_csv(out_file, index=False)
    except Exception:
        # don't crash after main; print traceback for debugging
        print("Error exporting experiment trial tables:")
        traceback.print_exc()

    print(f"Data successfully exported to {output_dir}")


if __name__ == "__main__":
    main()