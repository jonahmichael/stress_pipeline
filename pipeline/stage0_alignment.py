# pipeline/stage0_alignment.py

import numpy as np
import pandas as pd
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *


def load_csvs():
    eda_df = pd.read_csv(EDA_FILE)
    ppg_df = pd.read_csv(PPG_FILE)
    imu_df = pd.read_csv(IMU_FILE)
    return eda_df, ppg_df, imu_df


def to_seconds(df):
    t = df['Timestamp'].values.astype(float)
    return t - t[0]


def run_stage0():
    print('\n' + '='*60)
    print('  STAGE 0: Data Loading & Time Alignment')
    print('='*60)

    # ── Load ──────────────────────────────────────────────────────
    eda_df, ppg_df, imu_df = load_csvs()

    print(f'\n  [LOAD]  EDA  : {len(eda_df)} samples')
    print(f'          PPG  : {len(ppg_df)} samples')
    print(f'          IMU  : {len(imu_df)} samples')

    # ── Raw time axes (seconds from 0) ────────────────────────────
    t_eda = to_seconds(eda_df)
    t_ppg = to_seconds(ppg_df)
    t_imu = to_seconds(imu_df)

    # ── Common time window ────────────────────────────────────────
    t_start = max(t_eda[0], t_ppg[0], t_imu[0])
    t_end   = min(t_eda[-1], t_ppg[-1], t_imu[-1])
    duration = t_end - t_start

    print(f'\n  [ALIGN] Common window  : {t_start:.2f}s → {t_end:.2f}s')
    print(f'          Duration       : {duration:.2f}s')

    if duration < 10:
        print('  ⚠ WARNING: Overlap between sensors is less than 10 seconds!')

    # ── Shared 25 Hz grid ─────────────────────────────────────────
    FS_COMMON = 15   # down from 25
    time = np.arange(t_start, t_end, 1.0 / FS_COMMON)
    n    = len(time)

    print(f'\n  [GRID]  Common rate    : {FS_COMMON} Hz')
    print(f'          Grid samples   : {n}  ({n/FS_COMMON:.1f}s)')

    # ── Interpolate all signals onto common grid ──────────────────
    def interp(t_src, sig):
        return np.interp(time, t_src, sig)

    # PPG
    ppg_ir    = interp(t_ppg, ppg_df['PPG_IR'].values.astype(float))
    ppg_red   = interp(t_ppg, ppg_df['PPG_Red'].values.astype(float))
    ppg_green = interp(t_ppg, ppg_df['PPG_Green'].values.astype(float))

    # EDA + Temp
    eda    = interp(t_eda, eda_df['EDA'].values.astype(float))
    temp_1 = interp(t_eda, eda_df['Temp_1'].values.astype(float))
    temp_2 = interp(t_eda, eda_df['Temp_2'].values.astype(float))

    # IMU
    accel_x = interp(t_imu, imu_df['Accel_X'].values.astype(float))
    accel_y = interp(t_imu, imu_df['Accel_Y'].values.astype(float))
    accel_z = interp(t_imu, imu_df['Accel_Z'].values.astype(float))
    gyro_x  = interp(t_imu, imu_df['Gyro_X'].values.astype(float))
    gyro_y  = interp(t_imu, imu_df['Gyro_Y'].values.astype(float))
    gyro_z  = interp(t_imu, imu_df['Gyro_Z'].values.astype(float))

    # Acceleration magnitude (raw — before any filtering)
    acc_mag = np.sqrt(accel_x**2 + accel_y**2 + accel_z**2)

    print(f'\n  [CHECK] PPG IR   range : [{ppg_ir.min():.1f}, {ppg_ir.max():.1f}]')
    print(f'          EDA      range : [{eda.min():.4f}, {eda.max():.4f}] µS')
    print(f'          Acc mag  range : [{acc_mag.min():.3f}, {acc_mag.max():.3f}] g')

    print('\n  Stage 0 complete.')
    print('='*60)

    return {
        'time'      : time,
        'ppg_ir'    : ppg_ir,
        'ppg_red'   : ppg_red,
        'ppg_green' : ppg_green,
        'eda'       : eda,
        'temp_1'    : temp_1,
        'temp_2'    : temp_2,
        'accel_x'   : accel_x,
        'accel_y'   : accel_y,
        'accel_z'   : accel_z,
        'gyro_x'    : gyro_x,
        'gyro_y'    : gyro_y,
        'gyro_z'    : gyro_z,
        'acc_mag'   : acc_mag,
        'fs'        : FS_COMMON,
    }


if __name__ == '__main__':
    out = run_stage0()