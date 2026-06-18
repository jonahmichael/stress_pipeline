import pandas as pd
import numpy as np
import os

def reconstruct_acc_timestamps(user_dir: str, trip_num: int) -> pd.DataFrame:
    """
    ACC csv has no time column. Reconstruct from ABD's time range.
    Both cover the same session and same duration.
    """
    abd_path = os.path.join(user_dir, f'Trip_{trip_num}', f'abd_trip{trip_num}.csv')
    acc_path = os.path.join(user_dir, f'Trip_{trip_num}', f'acc_trip{trip_num}.csv')

    abd = pd.read_csv(abd_path)
    acc = pd.read_csv(acc_path)

    t_start = abd['time'].min()
    t_end   = abd['time'].max()

    acc['time'] = np.linspace(t_start, t_end, len(acc))

    return acc


if __name__ == '__main__':
    user_dir = r'D:\HEXOSKIN-DATA\user_17'
    
    for trip in range(1, 6):
        acc = reconstruct_acc_timestamps(user_dir, trip)
        print(f"Trip {trip} | rows: {len(acc)} | "
              f"time: {acc['time'].min():.2f} → {acc['time'].max():.2f}")