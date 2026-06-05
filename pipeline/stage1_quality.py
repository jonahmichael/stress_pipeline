# pipeline/stage1_quality.py

import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *


def load_data():
    eda_df = pd.read_csv(EDA_FILE)
    ppg_df = pd.read_csv(PPG_FILE)
    imu_df = pd.read_csv(IMU_FILE)
    return eda_df, ppg_df, imu_df


def build_time_axis(df):
    """Convert integer timestamps to float seconds starting from 0."""
    t = df['Timestamp'].values.astype(float)
    return t - t[0]


def check_eda_quality(eda_signal, fs=FS_EDA, window_sec=EDA_SQI_WINDOW_SEC):
    """
    Returns:
        sqi        : array of 0/1 per window (0=bad, 1=good)
        sqi_times  : start time of each window in seconds
    """
    win = int(window_sec * fs)
    sqi = []
    sqi_times = []

    for i in range(0, len(eda_signal) - win, win):
        seg = eda_signal[i:i + win]
        is_flat    = np.std(seg) < EDA_FLATLINE_STD
        is_clipped = False
        sqi.append(0 if (is_flat or is_clipped) else 1)
        sqi_times.append(i / fs)

    return np.array(sqi), np.array(sqi_times)


def compute_ppg_snr(ppg_signal, fs=FS_PPG, window_sec=5):
    """
    SNR per window: ratio of signal power in cardiac band (0.5–4 Hz)
    vs total power. Returns snr array and window start times.
    """
    from scipy.signal import welch
    win = int(window_sec * fs)
    snr_list = []
    times = []

    for i in range(0, len(ppg_signal) - win, win):
        seg = ppg_signal[i:i + win].astype(float)
        seg -= seg.mean()   # remove DC

        freqs, psd = welch(seg, fs=fs, nperseg=min(win, 64))

        cardiac = (freqs >= 0.5) & (freqs <= 4.0)
        noise   = ~cardiac

        signal_power = psd[cardiac].sum()
        noise_power  = psd[noise].sum() + 1e-10

        snr_db = 10 * np.log10(signal_power / noise_power)
        snr_list.append(snr_db)
        times.append(i / fs)

    return np.array(snr_list), np.array(times)


def gyro_drift_correction(gyro, acc_mag, fs=FS_IMU,
                          thresh_g=STATIONARY_THRESH_G):
    """
    Estimate gyro bias from stationary periods and subtract.
    gyro shape: (N, 3)
    acc_mag shape: (N,)
    """
    stationary_mask = acc_mag < thresh_g
    stationary_count = stationary_mask.sum()

    if stationary_count > fs * 5:
        bias = gyro[stationary_mask].mean(axis=0)
        source = 'stationary windows'
    else:
        # fallback: use first 10 seconds
        fallback_samples = int(fs * 10)
        bias = gyro[:fallback_samples].mean(axis=0)
        source = 'first 10s fallback'

    print(f'  Gyro bias correction source : {source}')
    print(f'  Bias (X,Y,Z): {bias.round(4)}')
    return gyro - bias


def run_stage1():
    print('=== STAGE 1: Quality Check & Resampling ===\n')

    eda_df, ppg_df, imu_df = load_data()

    # --- Time axes ---
    eda_time = build_time_axis(eda_df)
    ppg_time = build_time_axis(ppg_df)
    imu_time = build_time_axis(imu_df)

    # --- Raw signals ---
    eda_raw  = eda_df['EDA'].values
    ppg_ir   = ppg_df['PPG_IR'].values.astype(float)
    ppg_red  = ppg_df['PPG_Red'].values.astype(float)
    ppg_grn  = ppg_df['PPG_Green'].values.astype(float)

    accel = imu_df[['Accel_X', 'Accel_Y', 'Accel_Z']].values
    gyro  = imu_df[['Gyro_X',  'Gyro_Y',  'Gyro_Z']].values

    # --- Acceleration magnitude ---
    acc_mag = np.sqrt((accel ** 2).sum(axis=1))

    # --- EDA quality ---
    eda_sqi, sqi_times = check_eda_quality(eda_raw)
    good_windows = eda_sqi.sum()
    print(f'EDA SQI: {good_windows}/{len(eda_sqi)} windows good')
    if good_windows == 0:
        print('  WARNING: All EDA windows flagged as bad quality!')
    else:
        print(f'  Quality: {100*good_windows/len(eda_sqi):.0f}%')

    # --- PPG SNR ---
    ppg_snr, snr_times = compute_ppg_snr(ppg_ir)
    good_ppg = (ppg_snr > PPG_SNR_THRESHOLD).sum()
    print(f'\nPPG SNR (IR): {good_ppg}/{len(ppg_snr)} windows above threshold')
    print(f'  SNR values: {ppg_snr.round(2)}')

    # --- Gyro drift correction ---
    print('\nIMU Gyro Drift Correction:')
    gyro_corrected = gyro_drift_correction(gyro, acc_mag)
    print(f'  Gyro X range before: {gyro[:,0].min():.2f} -> {gyro[:,0].max():.2f}')
    print(f'  Gyro X range after : {gyro_corrected[:,0].min():.2f} -> {gyro_corrected[:,0].max():.2f}')

    # --- Package output for Stage 2 ---
    stage1_output = {
        'eda_raw'         : eda_raw,
        'eda_time'        : eda_time,
        'eda_sqi'         : eda_sqi,
        'ppg_ir'          : ppg_ir,
        'ppg_red'         : ppg_red,
        'ppg_green'       : ppg_grn,
        'ppg_time'        : ppg_time,
        'ppg_snr'         : ppg_snr,
        'accel'           : accel,
        'gyro'            : gyro_corrected,
        'acc_mag'         : acc_mag,
        'imu_time'        : imu_time,
    }

    print('\nStage 1 complete. Output keys:', list(stage1_output.keys()))
    return stage1_output


if __name__ == '__main__':
    out = run_stage1()