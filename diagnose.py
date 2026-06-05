# save as diagnose.py in D:\stress_pipeline

import numpy as np
import pandas as pd

eda_df = pd.read_csv('data/raw/eda_temp_emotibit.csv')
ppg_df = pd.read_csv('data/raw/ppg_emotibit.csv')
imu_df = pd.read_csv('data/raw/acc_n_gyro.csv')

eda = eda_df['EDA'].values
ppg_ir = ppg_df['PPG_IR'].values.astype(float)
accel = imu_df[['Accel_X','Accel_Y','Accel_Z']].values
acc_mag = np.sqrt((accel**2).sum(axis=1))

# EDA stats
print('=== EDA ===')
print(f'  mean : {eda.mean():.6f}')
print(f'  std  : {eda.std():.6f}')
print(f'  min  : {eda.min():.6f}')
print(f'  max  : {eda.max():.6f}')
print(f'  range: {eda.max()-eda.min():.6f}')

# EDA per 5s window std
fs_eda = 15
win = 5 * fs_eda
stds = [eda[i:i+win].std() for i in range(0, len(eda)-win, win)]
print(f'  per-window std values: {[round(s,6) for s in stds]}')

# PPG stats after DC removal
ppg_dc = ppg_ir - ppg_ir.mean()
print('\n=== PPG IR (DC removed) ===')
print(f'  std  : {ppg_dc.std():.2f}')
print(f'  min  : {ppg_dc.min():.2f}')
print(f'  max  : {ppg_dc.max():.2f}')

# IMU motion
print('\n=== IMU Acceleration Magnitude ===')
print(f'  mean : {acc_mag.mean():.3f} g')
print(f'  std  : {acc_mag.std():.3f} g')
print(f'  max  : {acc_mag.max():.3f} g')
print(f'  % time > 1.5g : {100*(acc_mag > 1.5).mean():.1f}%')
print(f'  % time < 0.1g : {100*(acc_mag < 0.1).mean():.1f}%')