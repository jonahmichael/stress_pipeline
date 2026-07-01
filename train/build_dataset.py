# train/build_dataset.py

"""
Builds the labeled feature table used to train the LDA model.

Expects:
    data/labeled_sessions/
        <subject>_<session_number>/
            low/    {ppg_emotibit.csv, eda_temp_emotibit.csv, acc_n_gyro.csv}
            medium/ {...}
            high/   {...}

Folder naming rule: <subject>_<session_number>
    "tamil_01"  -> subject="tamil", session_number="01"

Output: data/feature_table.csv with columns:
    session_id, subject, session_number, label,
    hr_mean, rmssd, pnn50, lf_hf_ratio, scl_mean, scr_count
"""

import os
import sys
import csv
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.stage0_alignment import run_stage0
from pipeline.stage1_motion import run_stage1
from pipeline.stage2a_ppg import run_stage2a
from pipeline.stage2b_eda import run_stage2b
from pipeline.stage3_baseline import run_stage3

import config

LABELED_SESSIONS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'labeled_sessions'
)

OUTPUT_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'feature_table.csv'
)

VALID_LABELS = ('low', 'medium', 'high')

FEATURE_KEYS = ['hr_mean', 'rmssd', 'pnn50', 'lf_hf_ratio', 'scl_mean', 'scr_count']


def find_subject_session_folders():
    if not os.path.isdir(LABELED_SESSIONS_DIR):
        return []
    return sorted([
        d for d in os.listdir(LABELED_SESSIONS_DIR)
        if os.path.isdir(os.path.join(LABELED_SESSIONS_DIR, d))
    ])


def parse_subject_session(folder_name):
    if '_' not in folder_name:
        return None, None
    subject, session_number = folder_name.rsplit('_', 1)
    return subject, session_number


def run_pipeline_on_condition_folder(condition_path):
    ppg_path = os.path.join(condition_path, 'ppg_emotibit.csv')
    eda_path = os.path.join(condition_path, 'eda_temp_emotibit.csv')
    imu_path = os.path.join(condition_path, 'acc_n_gyro.csv')

    missing = [p for p in (ppg_path, eda_path, imu_path) if not os.path.exists(p)]
    if missing:
        print(f'      ⚠ SKIPPING — missing files: {missing}')
        return None

    import pipeline.stage0_alignment as stage0_mod
    stage0_mod.EDA_FILE = eda_path
    stage0_mod.PPG_FILE = ppg_path
    stage0_mod.IMU_FILE = imu_path

    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)
    s3  = run_stage3(s2b)
    return s3


def extract_row(session_id, subject, session_number, label, stage3_out):
    hrv      = stage3_out['hrv_features']
    eda_feat = stage3_out['eda_features']

    return {
        'session_id'     : session_id,
        'subject'        : subject,
        'session_number' : session_number,
        'label'          : label,
        'hr_mean'        : hrv.get('hr_mean',     np.nan),
        'rmssd'          : hrv.get('rmssd',       np.nan),
        'pnn50'          : hrv.get('pnn50',       np.nan),
        'lf_hf_ratio'    : hrv.get('lf_hf_ratio', np.nan),
        'scl_mean'       : eda_feat.get('scl_mean',  np.nan),
        'scr_count'      : eda_feat.get('scr_count', np.nan),
    }


def _isnan(v):
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return True


def main():
    subject_session_folders = find_subject_session_folders()

    if not subject_session_folders:
        print(f'  ✗ No subject session folders found inside {LABELED_SESSIONS_DIR}')
        return

    rows = []
    skipped = []

    print('\n' + '='*60)
    print('  BUILDING LABELED FEATURE TABLE')
    print('='*60)

    for folder_name in subject_session_folders:
        subject, session_number = parse_subject_session(folder_name)

        if subject is None:
            print(f'\n  ⚠ SKIPPING {folder_name} — must be <subject>_<session_number>')
            skipped.append(folder_name)
            continue

        subject_session_path = os.path.join(LABELED_SESSIONS_DIR, folder_name)
        print(f'\n  Subject session: {folder_name}  '
              f'(subject={subject}, session={session_number})')

        for label in VALID_LABELS:
            condition_path = os.path.join(subject_session_path, label)

            if not os.path.isdir(condition_path):
                print(f'    ⚠ {label}/ not found — skipping')
                skipped.append(f'{folder_name}/{label}')
                continue

            session_id = f'{folder_name}_{label}'
            print(f'    → Processing {label}/')

            stage3_out = run_pipeline_on_condition_folder(condition_path)
            if stage3_out is None:
                skipped.append(session_id)
                continue

            row = extract_row(session_id, subject, session_number, label, stage3_out)
            rows.append(row)

            nan_feats = [k for k in FEATURE_KEYS if _isnan(row[k])]
            if nan_feats:
                print(f'      ⚠ NaN features: {nan_feats}')

    if not rows:
        print('\n  ✗ No usable sessions processed. Nothing written.')
        return

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['session_id', 'subject', 'session_number', 'label'] + FEATURE_KEYS
        )
        writer.writeheader()
        writer.writerows(rows)

    print('\n' + '='*60)
    print(f'  DONE')
    print('='*60)
    print(f'  Rows written  : {len(rows)}')
    print(f'  Skipped       : {len(skipped)}  {skipped if skipped else ""}')

    counts = {}
    for r in rows:
        counts[r['label']] = counts.get(r['label'], 0) + 1
    print(f'  Class counts  : {counts}')
    for lbl in VALID_LABELS:
        if counts.get(lbl, 0) < 5:
            print(f'  ⚠ WARNING: only {counts.get(lbl, 0)} rows for "{lbl}"')

    n_subjects = len(set(r['subject'] for r in rows))
    n_sessions = len(set((r['subject'], r['session_number']) for r in rows))
    print(f'  Subjects      : {n_subjects}  (sessions: {n_sessions})')
    if n_subjects < 2:
        print(f'  ⚠ Only 1 subject — leave-one-subject-out validation will not '
              f'be meaningful. Leave-one-session-out will be used instead.')

    print(f'\n  Output: {OUTPUT_CSV}')
    print('='*60)


if __name__ == '__main__':
    main()