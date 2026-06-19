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

from multiprocessing import Pool, cpu_count

def process_single_user(args):
    user_id, data_root = args
    user_dir  = os.path.join(data_root, user_id)
    user_rows = []

    for trip in range(1, 6):
        try:
            df = extract_trip_features(user_dir, trip, user_id)
            user_rows.append(df)
        except Exception as e:
            print(f"  ✗ {user_id} trip {trip} — {e}")

    if user_rows:
        user_df = pd.concat(user_rows, ignore_index=True)
        print(f"  ✓ {user_id} — {len(user_df)} windows")
        return user_df
    else:
        print(f"  ✗ {user_id} — all trips failed")
        return None


def process_all_users(data_root: str, output_path: str):
    users = sorted(get_all_users(data_root))
    print(f"Found {len(users)} users: {users}\n")
    print(f"Using {cpu_count()} CPU cores\n")

    args = [(user_id, data_root) for user_id in users]

    with Pool(processes=cpu_count()) as pool:
        results = pool.map(process_single_user, args)

    all_data = [r for r in results if r is not None]
    master   = pd.concat(all_data, ignore_index=True)
    master.to_csv(output_path, index=False)

    print(f"\n{'='*55}")
    print(f"Master dataset saved → {output_path}")
    print(f"Total windows  : {len(master)}")
    print(f"Total users    : {master['user_id'].nunique()}")
    print(f"NaN values     : {master.isnull().sum().sum()}")
    print(f"\nLabel distribution:")
    print(master['label'].value_counts().sort_index().to_string())
    
if __name__ == '__main__':
    process_all_users(DATA_ROOT, OUTPUT_PATH)