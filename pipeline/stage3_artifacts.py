# pipeline/stage3_artifacts.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *
from pipeline.stage1_quality import run_stage1
from pipeline.stage2_filtering import run_stage2


def eda_motion_artifact_rejection(eda, acc_mag, eda_time, imu_time,
                                   thresh_g=MOTION_THRESH_G):
    """
    Flag EDA samples that coincide with motion spikes.
    Returns a boolean mask: True = clean, False = motion artifact
    """
    # interpolate acc_mag onto EDA time axis
    acc_on_eda = np.interp(eda_time, imu_time, acc_mag)

    motion_mask  = acc_on_eda > thresh_g        # True where motion is high
    clean_mask   = ~motion_mask                 # True where EDA is clean

    n_flagged = motion_mask.sum()
    pct = 100 * n_flagged / len(eda)
    print(f'EDA  motion artifact: {n_flagged}/{len(eda)} samples flagged '
          f'({pct:.1f}%)')

    # replace flagged samples with linearly interpolated values
    eda_clean = eda.copy()
    if n_flagged > 0 and n_flagged < len(eda):
        idx = np.arange(len(eda))
        eda_clean = np.interp(idx, idx[clean_mask], eda[clean_mask])
        print(f'  Interpolated over {n_flagged} artifact samples')

    return eda_clean, clean_mask


def ppg_artifact_rejection_nlms(ppg, accel, fs=FS_PPG,
                                 mu=0.01, filter_len=32):
    """
    NLMS adaptive filter: uses accelerometer as reference to remove
    motion artifacts from PPG.
    accel shape: (N, 3) — will use magnitude as reference
    """
    # resample acc_mag to PPG length
    acc_mag = np.sqrt((accel ** 2).sum(axis=1))
    acc_ref = np.interp(
        np.linspace(0, 1, len(ppg)),
        np.linspace(0, 1, len(acc_mag)),
        acc_mag
    )
    # normalize reference
    acc_ref = acc_ref - acc_ref.mean()
    acc_std = acc_ref.std()
    if acc_std > 0:
        acc_ref = acc_ref / acc_std

    # NLMS filter
    w       = np.zeros(filter_len)
    ppg_out = np.zeros(len(ppg))
    eps     = 1e-6

    for n in range(filter_len, len(ppg)):
        x_vec    = acc_ref[n - filter_len:n][::-1]
        y_hat    = np.dot(w, x_vec)
        error    = ppg[n] - y_hat
        norm     = np.dot(x_vec, x_vec) + eps
        w        = w + (mu / norm) * error * x_vec
        ppg_out[n] = error   # residual = cleaned PPG

    # first filter_len samples: just copy original
    ppg_out[:filter_len] = ppg[:filter_len]

    noise_removed = np.std(ppg) - np.std(ppg_out)
    print(f'PPG  NLMS artifact removal | '
          f'std before={np.std(ppg):.2f}  after={np.std(ppg_out):.2f}  '
          f'noise removed={noise_removed:.2f}')

    return ppg_out


def imu_high_motion_window_rejection(acc_mag, imu_time, fs=FS_IMU,
                                      window_sec=5,
                                      thresh_g=MOTION_THRESH_G):
    """
    Label each window as clean or motion_contaminated.
    Returns list of dicts with window info.
    """
    win      = int(window_sec * fs)
    windows  = []

    for i in range(0, len(acc_mag) - win, win):
        seg        = acc_mag[i:i + win]
        mean_g     = seg.mean()
        std_g      = seg.std()
        peak_g     = seg.max()
        contaminated = peak_g > thresh_g

        windows.append({
            'start_sec'          : imu_time[i],
            'end_sec'            : imu_time[min(i + win, len(imu_time)-1)],
            'mean_g'             : round(mean_g, 4),
            'std_g'              : round(std_g, 4),
            'peak_g'             : round(peak_g, 4),
            'motion_contaminated': contaminated,
        })

    n_contaminated = sum(w['motion_contaminated'] for w in windows)
    print(f'IMU  window rejection: {n_contaminated}/{len(windows)} '
          f'windows motion-contaminated')
    for w in windows:
        flag = 'CONTAMINATED' if w['motion_contaminated'] else 'clean'
        print(f'  t={w["start_sec"]:.1f}-{w["end_sec"]:.1f}s  '
              f'peak={w["peak_g"]}g  [{flag}]')

    return windows


def run_stage3(stage2_out):
    print('\n=== STAGE 3: Artifact Removal ===\n')

    # --- EDA ---
    eda_clean, eda_clean_mask = eda_motion_artifact_rejection(
        stage2_out['eda_filt'],
        stage2_out['acc_mag'],
        stage2_out['eda_time'],
        stage2_out['imu_time'],
    )

    # --- PPG (IR channel — primary for HR) ---
    ppg_ir_clean = ppg_artifact_rejection_nlms(
        stage2_out['ppg_ir'],
        stage2_out['accel'],
    )

    # --- IMU window labeling ---
    print()
    imu_windows = imu_high_motion_window_rejection(
        stage2_out['acc_mag'],
        stage2_out['imu_time'],
    )

    # global motion contamination flag for the session
    n_contaminated = sum(w['motion_contaminated'] for w in imu_windows)
    motion_contaminated_flag = n_contaminated / len(imu_windows) > 0.3
    print(f'\n  Session motion_contaminated flag: {motion_contaminated_flag}')

    stage3_out = {
        # pass through
        'eda_time'               : stage2_out['eda_time'],
        'ppg_time'               : stage2_out['ppg_time'],
        'imu_time'               : stage2_out['imu_time'],
        'eda_sqi'                : stage2_out['eda_sqi'],
        'ppg_snr'                : stage2_out['ppg_snr'],
        'accel'                  : stage2_out['accel'],
        'gyro'                   : stage2_out['gyro'],
        'acc_mag'                : stage2_out['acc_mag'],
        # cleaned signals
        'eda_clean'              : eda_clean,
        'eda_clean_mask'         : eda_clean_mask,
        'ppg_ir_clean'           : ppg_ir_clean,
        'ppg_red'                : stage2_out['ppg_red'],
        'ppg_green'              : stage2_out['ppg_green'],
        # motion metadata
        'imu_windows'            : imu_windows,
        'motion_contaminated'    : motion_contaminated_flag,
    }

    print('\nStage 3 complete. Output keys:', list(stage3_out.keys()))
    return stage3_out


if __name__ == '__main__':
    s1 = run_stage1()
    s2 = run_stage2(s1)
    s3 = run_stage3(s2)