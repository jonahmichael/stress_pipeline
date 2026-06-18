import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from step2_extract_features import extract_trip_features

# ── Copy exact constants and all functions from step2_extract_features.py ──────
# (paste everything from step2 here below this comment,
#  from ECG_FS = 256 down to the end of extract_trip_features)
# ──────────────────────────────────────────────────────────────────────────────

DATA_ROOT   = r'D:\HEXOSKIN-DATA'
OUTPUT_PATH = r'D:\stress_pipeline\hexoskin\master_features.csv'

def get_all_users(data_root: str) -> list:
    return [d for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, d))]

def process_all_users(data_root: str, output_path: str):
    users = sorted(get_all_users(data_root))
    print(f"Found {len(users)} users: {users}\n")

    all_data   = []
    failed     = []

    for user_id in users:
        user_dir = os.path.join(data_root, user_id)
        user_rows = []
        user_ok   = True

        for trip in range(1, 6):
            try:
                df = extract_trip_features(user_dir, trip, user_id)
                user_rows.append(df)
            except Exception as e:
                print(f"  ✗ {user_id} trip {trip} — {e}")
                user_ok = False

        if user_rows:
            user_df = pd.concat(user_rows, ignore_index=True)
            all_data.append(user_df)
            status = "✓" if user_ok else "partial"
            print(f"  {status} {user_id} — {len(user_df)} windows")
        else:
            failed.append(user_id)
            print(f"  ✗ {user_id} — all trips failed, skipping")

    master = pd.concat(all_data, ignore_index=True)
    master.to_csv(output_path, index=False)

    print(f"\n{'='*55}")
    print(f"Master dataset saved → {output_path}")
    print(f"Total windows  : {len(master)}")
    print(f"Total users    : {master['user_id'].nunique()}")
    print(f"Features       : {len(master.columns) - 3}")  # minus user_id, trip, label
    print(f"NaN values     : {master.isnull().sum().sum()}")
    print(f"Failed users   : {failed if failed else 'none'}")
    print(f"\nLabel distribution:")
    print(master['label'].value_counts().sort_index().to_string())
    print(f"\nWindows per user (sample):")
    print(master.groupby('user_id')['window_idx'].count().to_string())

if __name__ == '__main__':
    process_all_users(DATA_ROOT, OUTPUT_PATH)