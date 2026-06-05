import pandas as pd

def load_raw(eda_path, ppg_path, imu_path):
    eda = pd.read_csv(eda_path)
    ppg = pd.read_csv(ppg_path)
    imu = pd.read_csv(imu_path)
    # parse timestamps to datetime, set as index
    for df in [eda, ppg, imu]:
        df['timestamp'] = pd.to_datetime(df.iloc[:, 0], unit='ms')
        df.set_index('timestamp', inplace=True)
    return eda, ppg, imu