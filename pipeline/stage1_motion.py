# pipeline/stage1_motion.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *
from scipy.signal import butter, sosfiltfilt
from pipeline.stage0_alignment import run_stage0


def butter_highpass(data, cutoff, fs, order=4):
    nyq = fs / 2
    sos = butter(order, cutoff / nyq, btype='high', output='sos')
    return sosfiltfilt(sos, data)


def compute_motion_mask(accel_x, accel_y, accel_z, fs,
                        window_sec=5.0, rms_thresh=0.15):
    """
    High-pass filter each accel axis to remove gravity,
    compute vector magnitude, then RMS per window.
    Returns:
        motion_mask   : bool array, one value per window (True = motion)
        rms_per_window: float array, RMS value per window
        window_times  : float array, start time of each window (seconds)
    """
    # ── High-pass @ 0.5 Hz — removes static gravity ──────────────
    ax_hp = butter_highpass(accel_x, cutoff=0.5, fs=fs)
    ay_hp = butter_highpass(accel_y, cutoff=0.5, fs=fs)
    az_hp = butter_highpass(accel_z, cutoff=0.5, fs=fs)

    # ── Dynamic acceleration magnitude ────────────────────────────
    dyn_mag = np.sqrt(ax_hp**2 + ay_hp**2 + az_hp**2)

    # ── RMS per 5-second window ───────────────────────────────────
    win        = int(window_sec * fs)
    n_windows  = len(dyn_mag) // win

    motion_mask    = []
    rms_per_window = []
    window_times   = []

    for i in range(n_windows):
        seg     = dyn_mag[i * win : (i + 1) * win]
        rms     = float(np.sqrt(np.mean(seg ** 2)))
        flagged = rms > rms_thresh

        motion_mask.append(flagged)
        rms_per_window.append(rms)
        window_times.append(float(i * window_sec))

    motion_mask    = np.array(motion_mask, dtype=bool)
    rms_per_window = np.array(rms_per_window)
    window_times   = np.array(window_times)

    return motion_mask, rms_per_window, window_times


def gyro_drift_correction(gyro_x, gyro_y, gyro_z, acc_mag, fs,
                           thresh_g=STATIONARY_THRESH_G):
    """
    Estimate gyro bias from stationary periods (acc_mag < thresh_g)
    and subtract. Falls back to first 10 seconds if no stationary
    period is long enough.
    """
    gyro = np.stack([gyro_x, gyro_y, gyro_z], axis=1)   # (N, 3)
    stationary_mask = acc_mag < thresh_g

    if stationary_mask.sum() > fs * 5:
        bias   = gyro[stationary_mask].mean(axis=0)
        source = 'stationary windows'
    else:
        fallback = int(fs * 10)
        bias     = gyro[:fallback].mean(axis=0)
        source   = 'first 10s fallback'

    print(f'\n  [GYRO]  Drift correction source : {source}')
    print(f'          Bias (X, Y, Z)          : {bias.round(4)}')

    gyro_corr = gyro - bias
    return gyro_corr[:, 0], gyro_corr[:, 1], gyro_corr[:, 2]


def compute_ppg_snr(ppg_ir, fs, window_sec=5):
    """
    SNR per window: power in cardiac band (0.5–4 Hz) vs total power.
    Returns snr array and window start times.
    """
    from scipy.signal import welch
    win      = int(window_sec * fs)
    snr_list = []
    times    = []

    for i in range(0, len(ppg_ir) - win, win):
        seg  = ppg_ir[i:i + win].astype(float)
        seg -= seg.mean()

        freqs, psd = welch(seg, fs=fs, nperseg=min(win, 64))
        cardiac    = (freqs >= 0.5) & (freqs <= 4.0)
        noise      = ~cardiac

        sig_pwr  = psd[cardiac].sum()
        noise_pwr = psd[noise].sum() + 1e-10
        snr_list.append(10 * np.log10(sig_pwr / noise_pwr))
        times.append(i / fs)

    return np.array(snr_list), np.array(times)


def run_stage1(stage0_out):
    print('\n' + '='*60)
    print('  STAGE 1: IMU Motion Artifact Mask')
    print('='*60)

    fs = stage0_out['fs']

    # ── Gyro drift correction ─────────────────────────────────────
    gyro_x, gyro_y, gyro_z = gyro_drift_correction(
        stage0_out['gyro_x'],
        stage0_out['gyro_y'],
        stage0_out['gyro_z'],
        stage0_out['acc_mag'],
        fs,
    )

    # ── Motion mask ───────────────────────────────────────────────
    motion_mask, rms_vals, win_times = compute_motion_mask(
        stage0_out['accel_x'],
        stage0_out['accel_y'],
        stage0_out['accel_z'],
        fs,
    )

    n_motion = int(motion_mask.sum())
    n_total  = len(motion_mask)
    pct      = 100.0 * n_motion / n_total

    print(f'\n  [MASK]  Window size    : 5s  ({int(5*fs)} samples)')
    print(f'          RMS threshold  : 0.15 g')
    print(f'          Total windows  : {n_total}')
    print(f'          Motion windows : {n_motion} / {n_total}  ({pct:.1f}%)')
    print(f'\n  {"Window":<12}  {"Start (s)":>10}  {"RMS (g)":>10}  {"Status"}')
    print(f'  {"-"*48}')
    for i, (t, rms, flag) in enumerate(zip(win_times, rms_vals, motion_mask)):
        status = 'MOTION ⚠' if flag else 'clean ✓'
        print(f'  {i:<12}  {t:>10.1f}  {rms:>10.4f}  {status}')
    print(f'  {"-"*48}')

    # ── PPG SNR ───────────────────────────────────────────────────
    ppg_snr, snr_times = compute_ppg_snr(stage0_out['ppg_ir'], fs)
    good_ppg = (ppg_snr > PPG_SNR_THRESHOLD).sum()

    print(f'\n  [PPG SNR]  Windows above {PPG_SNR_THRESHOLD} dB : '
          f'{good_ppg} / {len(ppg_snr)}')
    print(f'             SNR values : {ppg_snr.round(2)}')

    print('\n  Stage 1 complete.')
    print('='*60)

    return {
        **stage0_out,
        'gyro_x'      : gyro_x,
        'gyro_y'      : gyro_y,
        'gyro_z'      : gyro_z,
        'motion_mask' : motion_mask,      # bool, one per 5s window
        'motion_rms'  : rms_vals,         # float, RMS per window
        'window_times': win_times,        # float, start time per window
        'ppg_snr'     : ppg_snr,
        'snr_times'   : snr_times,
    }


if __name__ == '__main__':
    s0 = run_stage0()
    push_signal_to_dashboard(s0)   # ← add this line

    s1 = run_stage1(s0)