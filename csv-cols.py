# import pandas as pd
# print(pd.read_csv('data/raw/eda_temp_emotibit.csv').columns.tolist())
# print(pd.read_csv('data/raw/ppg_emotibit.csv').columns.tolist())
# print(pd.read_csv('data/raw/acc_n_gyro.csv').columns.tolist())

import pandas as pd
eda = pd.read_csv('data/raw/eda_temp_emotibit.csv')
ppg = pd.read_csv('data/raw/ppg_emotibit.csv')
imu = pd.read_csv('data/raw/acc_n_gyro.csv')
# print('=== EDA ===')
# print(eda[['Timestamp','EDA']].head())
# print('EDA shape:', eda.shape)
# print()
# print('=== PPG ===')
# print(ppg[['Timestamp','PPG_IR','PPG_Red','PPG_Green']].head())
# print('PPG shape:', ppg.shape)
# print()
# print('=== IMU ===')
# print(imu[['Timestamp','Accel_X','Gyro_X']].head())
# print('IMU shape:', imu.shape)

for name, df in [('EDA', eda), ('PPG', ppg), ('IMU', imu)]:
    duration = df['Timestamp'].max() - df['Timestamp'].min()
    fs = len(df) / duration if duration > 0 else 0
    print(name, ':', len(df), 'rows,', round(duration, 1), 'sec, ~', round(fs, 1), 'Hz')
    print('  Timestamp range:', df['Timestamp'].min(), '->', df['Timestamp'].max())

print()
print('EDA value range:', eda['EDA'].min(), '->', eda['EDA'].max())
print('PPG_IR range:', ppg['PPG_IR'].min(), '->', ppg['PPG_IR'].max())
print('Accel_X range:', imu['Accel_X'].min(), '->', imu['Accel_X'].max())
print('Gyro_X range:', imu['Gyro_X'].min(), '->', imu['Gyro_X'].max())