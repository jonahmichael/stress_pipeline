import pandas as pd
import numpy as np
import neurokit2 as nk
import os
import warnings
from scipy.signal import butter, filtfilt
warnings.filterwarnings('ignore')
# ── Constants ──────────────────────────────────────────────────────────────────
ECG_FS      = 256   # Hz
RESP_FS     = 128   # Hz
ACC_FS      = 64    # Hz
WINDOW_SEC  = 30    # seconds per window
STRIDE_SEC  = 15    # 50% overlap

ECG_WIN     = WINDOW_SEC * ECG_FS    # 7680 samples
RESP_WIN    = WINDOW_SEC * RESP_FS   # 3840 samples
ACC_WIN     = WINDOW_SEC * ACC_FS    # 1920 samples

ECG_STRIDE  = STRIDE_SEC * ECG_FS
RESP_STRIDE = STRIDE_SEC * RESP_FS
ACC_STRIDE  = STRIDE_SEC * ACC_FS

# ── Loaders ────────────────────────────────────────────────────────────────────
def load_trip(user_dir: str, trip_num: int) -> dict:
    base = os.path.join(user_dir, f'Trip_{trip_num}')
    ecg  = pd.read_csv(os.path.join(base, f'ecg_trip{trip_num}.csv'))
    abd  = pd.read_csv(os.path.join(base, f'abd_trip{trip_num}.csv'))
    tho  = pd.read_csv(os.path.join(base, f'tho_trip{trip_num}.csv'))
    acc  = pd.read_csv(os.path.join(base, f'acc_trip{trip_num}.csv'))

    # Reconstruct ACC timestamps from ABD
    acc['time'] = np.linspace(abd['time'].min(), abd['time'].max(), len(acc))

    return {'ecg': ecg, 'abd': abd, 'tho': tho, 'acc': acc}

# ── ECG Feature Extraction ─────────────────────────────────────────────────────
def remove_baseline_wander(ecg_signal: np.ndarray, fs: int = ECG_FS) -> np.ndarray:
    """
    High-pass Butterworth filter at 0.5 Hz cutoff.
    Removes low-frequency drift caused by breathing and body movement
    from ECG signal before R-peak detection and HRV extraction.
    Citation: Siam et al. (2023), Neural Computing and Applications —
    baseline wander removal by suppressing frequency components below 0.5 Hz.
    """
    nyq    = fs / 2.0
    cutoff = 0.5
    b, a   = butter(N=4, Wn=cutoff / nyq, btype='high')
    return filtfilt(b, a, ecg_signal)


def extract_ecg_features(window: np.ndarray, fs: int = ECG_FS) -> dict:
    try:
        window = remove_baseline_wander(window, fs)   # ← added
        signals, info = nk.ecg_process(window, sampling_rate=fs)
        
        hrv = nk.hrv_time(signals, sampling_rate=fs, show=False)

        return {
            'ecg_hr_mean':  signals['ECG_Rate'].mean(),
            'ecg_hr_std':   signals['ECG_Rate'].std(),
            'ecg_rmssd':    hrv['HRV_RMSSD'].values[0],
            'ecg_sdnn':     hrv['HRV_SDNN'].values[0],
            'ecg_pnn50':    hrv['HRV_pNN50'].values[0],
            'ecg_mean_rr':  hrv['HRV_MeanNN'].values[0],
        }
    except Exception:
        return {k: np.nan for k in
                ['ecg_hr_mean','ecg_hr_std','ecg_rmssd',
                 'ecg_sdnn','ecg_pnn50','ecg_mean_rr']}

# ── Respiration Feature Extraction ─────────────────────────────────────────────
def extract_resp_features(abd_window: np.ndarray,
                          tho_window: np.ndarray,
                          fs: int = RESP_FS) -> dict:
    try:
        abd_cleaned = nk.rsp_clean(abd_window, sampling_rate=fs)
        tho_cleaned = nk.rsp_clean(tho_window, sampling_rate=fs)

        abd_signals, _ = nk.rsp_process(abd_cleaned, sampling_rate=fs)
        tho_signals, _ = nk.rsp_process(tho_cleaned, sampling_rate=fs)

        return {
            'resp_abd_rate':      abd_signals['RSP_Rate'].mean(),
            'resp_abd_amplitude': abd_signals['RSP_Amplitude'].mean(),
            'resp_tho_rate':      tho_signals['RSP_Rate'].mean(),
            'resp_tho_amplitude': tho_signals['RSP_Amplitude'].mean(),
        }
    except Exception:
        return {k: np.nan for k in
                ['resp_abd_rate','resp_abd_amplitude',
                 'resp_tho_rate','resp_tho_amplitude']}

# ── ACC Feature Extraction ─────────────────────────────────────────────────────
def extract_acc_features(acc_window: pd.DataFrame) -> dict:
    x = acc_window['acc_x'].values
    y = acc_window['acc_y'].values
    z = acc_window['acc_z'].values
    mag = np.sqrt(x**2 + y**2 + z**2)

    return {
        'acc_x_mean': np.mean(x),   'acc_x_std': np.std(x),
        'acc_y_mean': np.mean(y),   'acc_y_std': np.std(y),
        'acc_z_mean': np.mean(z),   'acc_z_std': np.std(z),
        'acc_mag_mean': np.mean(mag),
        'acc_mag_std':  np.std(mag),
        'acc_rms':      np.sqrt(np.mean(mag**2)),
    }

# ── Windowed Feature Extraction for One Trip ───────────────────────────────────

def extract_trip_features(user_dir: str, trip_num: int, user_id: str) -> pd.DataFrame:
    data = load_trip(user_dir, trip_num)

    ecg_sig  = data['ecg']['ECG_1'].values
    abd_sig  = data['abd']['rsp_abd'].values.astype(float)
    tho_sig  = data['tho']['rsp_tho'].values.astype(float)
    acc_df   = data['acc'][['acc_x','acc_y','acc_z']]

    # ── Variable stride per trip (Tzevelekakis et al., 2021) ──────────────────
    # Calm trip (trip_1) uses smaller stride to generate more windows
    # from the minority class, addressing class imbalance without
    # synthetic data generation.
    # Citation: Tzevelekakis et al. (2021), Sensors, Section 3.2
    # "To generate more data for the training sets, we tested a data
    #  augmentation method following a sliding window approach."
    if trip_num == 1:
        stride_sec  = 5    # smaller stride → more calm windows
    else:
        stride_sec  = 15   # standard stride for stress trips

    ecg_stride  = stride_sec * ECG_FS
    resp_stride = stride_sec * RESP_FS
    acc_stride  = stride_sec * ACC_FS

    n_ecg_wins  = (len(ecg_sig)  - ECG_WIN)  // ecg_stride  + 1
    n_resp_wins = (len(abd_sig)  - RESP_WIN) // resp_stride + 1
    n_acc_wins  = (len(acc_df)   - ACC_WIN)  // acc_stride  + 1
    n_windows   = min(n_ecg_wins, n_resp_wins, n_acc_wins)

    rows = []
    for i in range(n_windows):
        ecg_w = ecg_sig [i*ecg_stride  : i*ecg_stride  + ECG_WIN]
        abd_w = abd_sig [i*resp_stride : i*resp_stride + RESP_WIN]
        tho_w = tho_sig [i*resp_stride : i*resp_stride + RESP_WIN]
        acc_w = acc_df.iloc[i*acc_stride : i*acc_stride + ACC_WIN]

        feats = {}
        feats.update(extract_ecg_features(ecg_w))
        feats.update(extract_resp_features(abd_w, tho_w))
        feats.update(extract_acc_features(acc_w))
        feats['window_idx'] = i
        feats['trip']       = trip_num
        feats['label']      = trip_num - 1
        feats['user_id']    = user_id

        rows.append(feats)

    return pd.DataFrame(rows)
# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    user_dir = r'D:\HEXOSKIN-DATA\user_12'
    user_id  = 'user_12'

    all_trips = []
    for trip in range(1, 6):
        print(f"Processing trip {trip}...", end=' ')
        df = extract_trip_features(user_dir, trip, user_id)
        nan_count = df.isnull().sum().sum()
        print(f"{len(df)} windows | {nan_count} NaN values")
        all_trips.append(df)

    subject_df = pd.concat(all_trips, ignore_index=True)
    print(f"\nTotal windows for {user_id}: {len(subject_df)}")
    print(f"Label distribution:\n{subject_df['label'].value_counts().sort_index()}")
    print(f"\nFeature columns: {[c for c in subject_df.columns if c not in ['window_idx','trip','label','user_id']]}")
    print(f"\nSample row:\n{subject_df.iloc[0]}")