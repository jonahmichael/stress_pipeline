# pipeline/stage2_filtering.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *
from scipy.signal import butter, sosfiltfilt
from pipeline.stage1_quality import run_stage1


def butter_lowpass(data, cutoff, fs, order=FILTER_ORDER):
    nyq = fs / 2
    sos = butter(order, cutoff / nyq, btype='low', output='sos')
    return sosfiltfilt(sos, data)


def butter_bandpass(data, low, high, fs, order=FILTER_ORDER):
    nyq = fs / 2
    sos = butter(order, [low / nyq, high / nyq], btype='band', output='sos')
    return sosfiltfilt(sos, data)


def run_stage2(stage1_out):
    print('=== STAGE 2: Filtering ===\n')

    # --- EDA: low-pass <= 1 Hz ---
    eda_filt = butter_lowpass(stage1_out['eda_raw'], EDA_LP_CUTOFF, FS_EDA)
    eda_change = np.abs(stage1_out['eda_raw'] - eda_filt)
    print(f'EDA  low-pass  {EDA_LP_CUTOFF} Hz  | noise removed  mean={eda_change.mean():.6f}  max={eda_change.max():.6f}')

    # --- PPG: bandpass 0.5–8 Hz (all 3 channels) ---
    ppg_ir_filt  = butter_bandpass(stage1_out['ppg_ir'],    PPG_BP_LOW, PPG_BP_HIGH, FS_PPG)
    ppg_red_filt = butter_bandpass(stage1_out['ppg_red'],   PPG_BP_LOW, PPG_BP_HIGH, FS_PPG)
    ppg_grn_filt = butter_bandpass(stage1_out['ppg_green'], PPG_BP_LOW, PPG_BP_HIGH, FS_PPG)

    for name, raw, filt in [
        ('PPG_IR ', stage1_out['ppg_ir'],    ppg_ir_filt),
        ('PPG_Red', stage1_out['ppg_red'],   ppg_red_filt),
        ('PPG_Grn', stage1_out['ppg_green'], ppg_grn_filt),
    ]:
        print(f'{name} bandpass {PPG_BP_LOW}-{PPG_BP_HIGH} Hz | '
              f'raw std={np.std(raw):.1f}  filtered std={np.std(filt):.1f}')

    # --- IMU: low-pass <= 5 Hz (accel + gyro, all axes) ---
    accel_filt = np.stack([
        butter_lowpass(stage1_out['accel'][:, i], IMU_LP_CUTOFF, FS_IMU)
        for i in range(3)], axis=1)

    gyro_filt = np.stack([
        butter_lowpass(stage1_out['gyro'][:, i], IMU_LP_CUTOFF, FS_IMU)
        for i in range(3)], axis=1)

    acc_mag_filt = np.sqrt((accel_filt ** 2).sum(axis=1))

    print(f'IMU  low-pass  {IMU_LP_CUTOFF} Hz  | '
          f'accel_mag before std={stage1_out["acc_mag"].std():.4f}  '
          f'after std={acc_mag_filt.std():.4f}')
    print(f'  Gyro X range after filter: '
          f'{gyro_filt[:,0].min():.2f} -> {gyro_filt[:,0].max():.2f}')

    stage2_out = {
        # pass through unchanged
        'eda_time'    : stage1_out['eda_time'],
        'ppg_time'    : stage1_out['ppg_time'],
        'imu_time'    : stage1_out['imu_time'],
        'eda_sqi'     : stage1_out['eda_sqi'],
        'ppg_snr'     : stage1_out['ppg_snr'],
        # filtered signals
        'eda_filt'    : eda_filt,
        'ppg_ir'      : ppg_ir_filt,
        'ppg_red'     : ppg_red_filt,
        'ppg_green'   : ppg_grn_filt,
        'accel'       : accel_filt,
        'gyro'        : gyro_filt,
        'acc_mag'     : acc_mag_filt,
    }

    print('\nStage 2 complete. Output keys:', list(stage2_out.keys()))
    return stage2_out


if __name__ == '__main__':
    s1 = run_stage1()
    s2 = run_stage2(s1)