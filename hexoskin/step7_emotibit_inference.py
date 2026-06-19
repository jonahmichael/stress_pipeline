import pandas as pd
import numpy as np
import neurokit2 as nk
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
import pickle
import warnings
warnings.filterwarnings('ignore')

# ── Constants ──────────────────────────────────────────────────────────────────
PPG_FS      = 25    # Hz — EmotiBit PPG sampling rate
ACC_FS_EMO  = 25    # Hz — EmotiBit ACC sampling rate
WINDOW_SEC  = 30    # same window size as Hexoskin training
STRIDE_SEC  = 15    # same stride as Hexoskin stress windows

PPG_WIN     = WINDOW_SEC * PPG_FS     # 750 samples
ACC_WIN     = WINDOW_SEC * ACC_FS_EMO # 750 samples
PPG_STRIDE  = STRIDE_SEC * PPG_FS
ACC_STRIDE  = STRIDE_SEC * ACC_FS_EMO

MASTER_CSV   = r'D:\stress_pipeline\hexoskin\master_features.csv'
RANDOM_STATE = 42

FEATURE_COLS = [
    'ecg_hr_mean', 'ecg_mean_rr', 'ecg_rmssd', 'ecg_sdnn', 'ecg_pnn50',
    'acc_x_mean', 'acc_x_std',
    'acc_y_mean', 'acc_y_std',
    'acc_z_mean', 'acc_z_std',
    'acc_mag_mean', 'acc_mag_std', 'acc_rms'
]

# ── Step 1 — Load EmotiBit files ───────────────────────────────────────────────
def load_emotibit(ppg_path: str, acc_path: str) -> dict:
    ppg = pd.read_csv(ppg_path)
    acc = pd.read_csv(acc_path)

    # Use Green PPG channel — best SNR for wrist/forearm HRV extraction
    # Green light (~530nm) has optimal absorption by hemoglobin at skin surface
    # Reference: Tamura et al. (2014), IEEE Reviews in Biomedical Engineering
    ppg_signal = ppg['PPG_Green'].values.astype(float)
    ppg_time   = ppg['Timestamp'].values

    acc_x = acc['Accel_X'].values.astype(float)
    acc_y = acc['Accel_Y'].values.astype(float)
    acc_z = acc['Accel_Z'].values.astype(float)
    acc_time = acc['Timestamp'].values

    print(f"PPG: {len(ppg_signal)} samples | "
          f"duration: {ppg_time[-1]-ppg_time[0]:.1f}s | fs: ~{PPG_FS}Hz")
    print(f"ACC: {len(acc_x)} samples | "
          f"duration: {acc_time[-1]-acc_time[0]:.1f}s | fs: ~{ACC_FS_EMO}Hz")

    return {
        'ppg': ppg_signal, 'ppg_time': ppg_time,
        'acc_x': acc_x, 'acc_y': acc_y, 'acc_z': acc_z,
        'acc_time': acc_time
    }

# ── Step 2 — PPG → HRV Features ───────────────────────────────────────────────
def extract_ppg_hrv_features(window: np.ndarray, fs: int = PPG_FS) -> dict:
    """
    Extract HRV features from PPG window using neurokit2.
    PPG peak detection → pseudo-RR intervals → HRV time-domain features.
    These map directly to the ECG-derived HRV features used in Hexoskin training:
      ecg_hr_mean  ← ppg HR mean
      ecg_mean_rr  ← ppg mean peak-to-peak interval
      ecg_rmssd    ← ppg RMSSD
      ecg_sdnn     ← ppg SDNN
      ecg_pnn50    ← ppg pNN50
    Citation: Castaneda et al. (2018), Sensors —
    PPG-derived HRV features are valid proxies for ECG-derived HRV
    in ambulatory stress detection settings.
    """
    try:
        # Clean PPG signal
        ppg_cleaned = nk.ppg_clean(window, sampling_rate=fs)

        # Find peaks
        peaks, info = nk.ppg_peaks(ppg_cleaned, sampling_rate=fs)
        peak_indices = np.where(peaks['PPG_Peaks'] == 1)[0]

        if len(peak_indices) < 4:
            raise ValueError("Too few peaks detected")

        # Compute RR intervals in milliseconds
        rr_intervals = np.diff(peak_indices) / fs * 1000

        # Filter physiologically implausible RR intervals
        # Valid HR range: 40–180 bpm → RR: 333–1500ms
        rr_intervals = rr_intervals[(rr_intervals > 333) & (rr_intervals < 1500)]

        if len(rr_intervals) < 3:
            raise ValueError("Too few valid RR intervals")

        # HR from RR
        hr_mean = 60000 / np.mean(rr_intervals)
        hr_std  = np.std(60000 / rr_intervals)

        # HRV time-domain features
        mean_rr = np.mean(rr_intervals)
        sdnn    = np.std(rr_intervals)
        diff_rr = np.diff(rr_intervals)
        rmssd   = np.sqrt(np.mean(diff_rr**2))
        pnn50   = np.sum(np.abs(diff_rr) > 50) / len(diff_rr) * 100

        return {
            'ecg_hr_mean': hr_mean,
            'ecg_mean_rr': mean_rr,
            'ecg_rmssd':   rmssd,
            'ecg_sdnn':    sdnn,
            'ecg_pnn50':   pnn50,
        }

    except Exception as e:
        print(f"    PPG HRV extraction failed: {e}")
        return {k: np.nan for k in
                ['ecg_hr_mean','ecg_mean_rr','ecg_rmssd','ecg_sdnn','ecg_pnn50']}

# ── Step 3 — ACC Features ──────────────────────────────────────────────────────
def extract_acc_features_emotibit(acc_x, acc_y, acc_z) -> dict:
    """
    Same statistical ACC features as Hexoskin training.
    Direct mapping — both devices record 3-axis accelerometer.
    Note: axis orientation may differ between devices (domain shift).
    """
    mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
    return {
        'acc_x_mean': np.mean(acc_x),  'acc_x_std': np.std(acc_x),
        'acc_y_mean': np.mean(acc_y),  'acc_y_std': np.std(acc_y),
        'acc_z_mean': np.mean(acc_z),  'acc_z_std': np.std(acc_z),
        'acc_mag_mean': np.mean(mag),
        'acc_mag_std':  np.std(mag),
        'acc_rms':      np.sqrt(np.mean(mag**2)),
    }

# ── Step 4 — Windowed Feature Extraction ──────────────────────────────────────
def extract_emotibit_features(data: dict, subject_id: str) -> pd.DataFrame:
    ppg   = data['ppg']
    acc_x = data['acc_x']
    acc_y = data['acc_y']
    acc_z = data['acc_z']

    # Align window counts across signals
    n_ppg_wins = (len(ppg)   - PPG_WIN) // PPG_STRIDE + 1
    n_acc_wins = (len(acc_x) - ACC_WIN) // ACC_STRIDE + 1
    n_windows  = min(n_ppg_wins, n_acc_wins)

    print(f"  Extracting {n_windows} windows...")

    rows = []
    for i in range(n_windows):
        ppg_w  = ppg  [i*PPG_STRIDE : i*PPG_STRIDE + PPG_WIN]
        ax_w   = acc_x[i*ACC_STRIDE : i*ACC_STRIDE + ACC_WIN]
        ay_w   = acc_y[i*ACC_STRIDE : i*ACC_STRIDE + ACC_WIN]
        az_w   = acc_z[i*ACC_STRIDE : i*ACC_STRIDE + ACC_WIN]

        feats = {}
        feats.update(extract_ppg_hrv_features(ppg_w))
        feats.update(extract_acc_features_emotibit(ax_w, ay_w, az_w))
        feats['window_idx'] = i
        feats['subject_id'] = subject_id

        rows.append(feats)

    return pd.DataFrame(rows)

# ── Step 5 — Per-Subject Normalization ────────────────────────────────────────
def normalize_emotibit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-subject normalization using the FIRST window as calm baseline.
    Since EmotiBit sessions may not have a labeled calm trip,
    we use the first 30 seconds as the baseline reference.
    This mirrors the Hexoskin approach of using Trip 1 (calm) mean
    as the normalization baseline.
    Citation: Tzevelekakis et al. (2021), Sensors, Section 3.1.4
    """
    df = df.copy()
    available = [c for c in FEATURE_COLS if c in df.columns]

    # Use first window as baseline
    baseline = df.iloc[0][available]
    df[available] = df[available] - baseline

    print(f"  Per-subject normalization applied using window 0 as baseline")
    return df

# ── Step 6 — Train RF on Hexoskin, Infer on EmotiBit ─────────────────────────
def train_hexoskin_model():
    """
    Retrain RF on full Hexoskin master dataset.
    Returns trained model and scaler.
    """
    df = pd.read_csv(MASTER_CSV)
    df = df.dropna(subset=FEATURE_COLS)

    # Per-subject normalization
    for user_id in df['user_id'].unique():
        user_mask = df['user_id'] == user_id
        calm_mask = user_mask & (df['label'] == 0)
        if calm_mask.sum() == 0:
            continue
        baseline_mean = df.loc[calm_mask, FEATURE_COLS].mean()
        df.loc[user_mask, FEATURE_COLS] = (
            df.loc[user_mask, FEATURE_COLS] - baseline_mean
        )

    # Binary labels
    df['binary_label'] = (df['label'] > 0).astype(int)

    X = df[FEATURE_COLS].values
    y = df['binary_label'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_scaled, y)
    print(f"  RF trained on {len(X)} Hexoskin windows")

    return rf, scaler

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    PPG_PATH = r'D:\stress_pipeline\hexoskin\emotibit_data\ppg_emotibit.csv'
    ACC_PATH = r'D:\stress_pipeline\hexoskin\emotibit_data\acc_n_gyro.csv'
    SUBJECT  = 'emotibit_subject_1'

    print("="*55)
    print("STEP 1 — Loading EmotiBit data")
    print("="*55)
    data = load_emotibit(PPG_PATH, ACC_PATH)

    print("\n" + "="*55)
    print("STEP 2 — Extracting features from EmotiBit")
    print("="*55)
    emo_df = extract_emotibit_features(data, SUBJECT)
    print(f"  Raw features extracted: {len(emo_df)} windows")
    print(f"  NaN windows: {emo_df[FEATURE_COLS].isnull().any(axis=1).sum()}")

    # Drop NaN windows
    emo_df = emo_df.dropna(subset=FEATURE_COLS)
    print(f"  Clean windows: {len(emo_df)}")

    print("\n" + "="*55)
    print("STEP 3 — Per-subject normalization")
    print("="*55)
    emo_df = normalize_emotibit(emo_df)

    print("\n" + "="*55)
    print("STEP 4 — Training RF on Hexoskin data")
    print("="*55)
    rf, scaler = train_hexoskin_model()

    print("\n" + "="*55)
    print("STEP 5 — Inference on EmotiBit")
    print("="*55)
    X_emo     = emo_df[FEATURE_COLS].values
    X_emo_sc  = scaler.transform(X_emo)
    preds     = rf.predict(X_emo_sc)
    probs     = rf.predict_proba(X_emo_sc)

    emo_df['prediction']   = preds
    emo_df['prob_calm']    = probs[:, 0]
    emo_df['prob_stress']  = probs[:, 1]
    emo_df['label_text']   = emo_df['prediction'].map({0: 'CALM', 1: 'STRESS'})

    print(f"\nWindow-by-window predictions:")
    print(f"{'Window':<10} {'Label':<10} {'P(calm)':<12} {'P(stress)':<12}")
    print("-" * 44)
    for _, row in emo_df.iterrows():
        print(f"  {int(row['window_idx']):<8} "
              f"  {row['label_text']:<8} "
              f"  {row['prob_calm']:.3f}       "
              f"  {row['prob_stress']:.3f}")

    stress_pct = (preds == 1).mean() * 100
    calm_pct   = (preds == 0).mean() * 100
    print(f"\nSummary:")
    print(f"  Total windows : {len(preds)}")
    print(f"  Calm          : {(preds==0).sum()} ({calm_pct:.1f}%)")
    print(f"  Stress        : {(preds==1).sum()} ({stress_pct:.1f}%)")