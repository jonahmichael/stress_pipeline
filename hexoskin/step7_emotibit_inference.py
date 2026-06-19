import pandas as pd
import numpy as np
import neurokit2 as nk
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── Constants ──────────────────────────────────────────────────────────────────
PPG_FS       = 25
ACC_FS_EMO   = 25
WINDOW_SEC   = 30
STRIDE_SEC   = 15
WARMUP_SEC   = 15    # trim first 15 seconds — sensor initialization

PPG_WIN      = WINDOW_SEC * PPG_FS
ACC_WIN      = WINDOW_SEC * ACC_FS_EMO
PPG_STRIDE   = STRIDE_SEC * PPG_FS
ACC_STRIDE   = STRIDE_SEC * ACC_FS_EMO
WARMUP_PPG   = WARMUP_SEC * PPG_FS
WARMUP_ACC   = WARMUP_SEC * ACC_FS_EMO

MASTER_CSV   = r'D:\stress_pipeline\hexoskin\master_features.csv'
RANDOM_STATE = 42

FEATURE_COLS = [
    'ecg_hr_mean', 'ecg_mean_rr', 'ecg_rmssd', 'ecg_sdnn', 'ecg_pnn50',
    'acc_x_mean', 'acc_x_std',
    'acc_y_mean', 'acc_y_std',
    'acc_z_mean', 'acc_z_std',
    'acc_mag_mean', 'acc_mag_std', 'acc_rms'
]

# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING STEP 1 — Trim Initialization Period
# EmotiBit sensors require a warmup period after power-on.
# ACC zeros and unstable PPG values in the first ~15 seconds
# are sensor initialization artifacts, not real physiological data.
# Trimming prevents these from corrupting the first feature windows.
# ══════════════════════════════════════════════════════════════════════════════
def trim_initialization(signal: np.ndarray, warmup_samples: int) -> np.ndarray:
    return signal[warmup_samples:]


# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING STEP 2 — PPG Bandpass Filter (0.5–4.0 Hz)
# Removes:
#   - Below 0.5 Hz: baseline drift, slow motion artifacts, breathing artifacts
#   - Above 4.0 Hz: high-frequency noise, electrical interference
# Keeps: valid cardiac pulse frequencies (0.5–4.0 Hz = 30–240 bpm)
# This is equivalent to the ECG baseline wander removal applied to Hexoskin,
# adapted for PPG signal characteristics.
# Citation: Castaneda et al. (2018), Int. J. Biosensors & Bioelectronics —
# bandpass filtering is standard preprocessing for wrist PPG signals.
# Siam et al. (2023) — signal-specific filtering before feature extraction.
# ══════════════════════════════════════════════════════════════════════════════
def bandpass_ppg(signal: np.ndarray, fs: int = PPG_FS,
                 low: float = 0.5, high: float = 4.0) -> np.ndarray:
    nyq   = fs / 2.0
    b, a  = butter(N=4, Wn=[low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)


# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING STEP 3 — ACC Low-pass Filter (< 20 Hz)
# Removes high-frequency vibration artifacts above normal body movement range.
# Human body movement is typically below 10–15 Hz.
# Anything above 20 Hz in ACC is mechanical noise, not physiological signal.
# Citation: Gjoreski et al. (2017), Journal of Biomedical Informatics —
# low-pass filtering of ACC before activity feature extraction.
# ══════════════════════════════════════════════════════════════════════════════
def lowpass_acc(signal: np.ndarray, fs: int = ACC_FS_EMO,
                cutoff: float = 10.0) -> np.ndarray:
    """
    Cutoff set to 10 Hz — well below Nyquist (12.5 Hz at 25 Hz sampling rate).
    Human body movement is typically below 10 Hz so this retains all
    physiologically relevant motion while removing high-frequency noise.
    """
    
    nyq  = fs / 2.0
    b, a = butter(N=4, Wn=cutoff/nyq, btype='low')
    return filtfilt(b, a, signal)


# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING STEP 4 — Motion Artifact Detection
# Uses ACC magnitude as a proxy for motion intensity.
# Windows with high ACC RMS (above threshold) are flagged as motion-corrupted.
# PPG HRV features from these windows are unreliable and should be treated
# with lower confidence.
# Citation: Khowaja et al. (2021), Soft Computing — ACC used alongside
# HRV sensors to improve stress detection reliability.
# ══════════════════════════════════════════════════════════════════════════════
MOTION_THRESHOLD = 0.05   # g — windows above this ACC RMS are flagged

def detect_motion_artifacts(acc_x, acc_y, acc_z) -> float:
    """
    Remove gravity component before computing motion RMS.
    Gravity contributes ~1g constant offset to ACC magnitude.
    We subtract the mean of each axis (which approximates static gravity)
    to isolate dynamic motion only.
    """
    # Remove static gravity component per axis
    ax = acc_x - np.mean(acc_x)
    ay = acc_y - np.mean(acc_y)
    az = acc_z - np.mean(acc_z)

    mag = np.sqrt(ax**2 + ay**2 + az**2)
    return float(np.sqrt(np.mean(mag**2)))


# ── Load EmotiBit ──────────────────────────────────────────────────────────────
def load_emotibit(ppg_path: str, acc_path: str) -> dict:
    ppg = pd.read_csv(ppg_path)
    acc = pd.read_csv(acc_path)

    ppg_signal = ppg['PPG_Green'].values.astype(float)
    ppg_time   = ppg['Timestamp'].values
    acc_x      = acc['Accel_X'].values.astype(float)
    acc_y      = acc['Accel_Y'].values.astype(float)
    acc_z      = acc['Accel_Z'].values.astype(float)
    acc_time   = acc['Timestamp'].values

    print(f"  Raw PPG : {len(ppg_signal)} samples | "
          f"duration: {ppg_time[-1]-ppg_time[0]:.1f}s")
    print(f"  Raw ACC : {len(acc_x)} samples | "
          f"duration: {acc_time[-1]-acc_time[0]:.1f}s")

    return {
        'ppg': ppg_signal, 'ppg_time': ppg_time,
        'acc_x': acc_x, 'acc_y': acc_y, 'acc_z': acc_z,
        'acc_time': acc_time
    }


# ── Full Preprocessing Pipeline ────────────────────────────────────────────────
def preprocess_emotibit(data: dict) -> dict:
    print("\n  [1] Trimming initialization period "
          f"({WARMUP_SEC}s = {WARMUP_PPG} PPG samples, "
          f"{WARMUP_ACC} ACC samples)...")
    ppg   = trim_initialization(data['ppg'],   WARMUP_PPG)
    acc_x = trim_initialization(data['acc_x'], WARMUP_ACC)
    acc_y = trim_initialization(data['acc_y'], WARMUP_ACC)
    acc_z = trim_initialization(data['acc_z'], WARMUP_ACC)

    print(f"  After trim — PPG: {len(ppg)} samples | "
          f"ACC: {len(acc_x)} samples")

    print("\n  [2] Bandpass filtering PPG (0.5–4.0 Hz)...")
    ppg_filtered = bandpass_ppg(ppg)
    print(f"  PPG range before: {data['ppg'].min():.1f} → {data['ppg'].max():.1f}")
    print(f"  PPG range after : {ppg_filtered.min():.4f} → {ppg_filtered.max():.4f}")

    print("\n  [3] Low-pass filtering ACC (< 10 Hz)...")
    acc_x_filtered = lowpass_acc(acc_x)
    acc_y_filtered = lowpass_acc(acc_y)
    acc_z_filtered = lowpass_acc(acc_z)

    return {
        'ppg':   ppg_filtered,
        'acc_x': acc_x_filtered,
        'acc_y': acc_y_filtered,
        'acc_z': acc_z_filtered,
    }


# ── Feature Extraction ─────────────────────────────────────────────────────────
def extract_ppg_hrv_features(window: np.ndarray, fs: int = PPG_FS) -> dict:
    try:
        ppg_cleaned  = nk.ppg_clean(window, sampling_rate=fs)
        peaks, info  = nk.ppg_peaks(ppg_cleaned, sampling_rate=fs)
        peak_indices = np.where(peaks['PPG_Peaks'] == 1)[0]

        if len(peak_indices) < 4:
            raise ValueError("Too few peaks")

        rr_intervals = np.diff(peak_indices) / fs * 1000
        rr_intervals = rr_intervals[
            (rr_intervals > 333) & (rr_intervals < 1500)
        ]

        if len(rr_intervals) < 3:
            raise ValueError("Too few valid RR intervals")

        mean_rr = np.mean(rr_intervals)
        sdnn    = np.std(rr_intervals)
        diff_rr = np.diff(rr_intervals)
        rmssd   = np.sqrt(np.mean(diff_rr**2))
        pnn50   = np.sum(np.abs(diff_rr) > 50) / len(diff_rr) * 100
        hr_mean = 60000 / mean_rr

        return {
            'ecg_hr_mean': hr_mean,
            'ecg_mean_rr': mean_rr,
            'ecg_rmssd':   rmssd,
            'ecg_sdnn':    sdnn,
            'ecg_pnn50':   pnn50,
        }
    except Exception as e:
        return {k: np.nan for k in
                ['ecg_hr_mean','ecg_mean_rr','ecg_rmssd',
                 'ecg_sdnn','ecg_pnn50']}


def extract_acc_features_emotibit(acc_x, acc_y, acc_z) -> dict:
    mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
    return {
        'acc_x_mean': np.mean(acc_x),  'acc_x_std': np.std(acc_x),
        'acc_y_mean': np.mean(acc_y),  'acc_y_std': np.std(acc_y),
        'acc_z_mean': np.mean(acc_z),  'acc_z_std': np.std(acc_z),
        'acc_mag_mean': np.mean(mag),
        'acc_mag_std':  np.std(mag),
        'acc_rms':      np.sqrt(np.mean(mag**2)),
    }


def extract_emotibit_features(data: dict, subject_id: str) -> pd.DataFrame:
    ppg   = data['ppg']
    acc_x = data['acc_x']
    acc_y = data['acc_y']
    acc_z = data['acc_z']

    n_ppg_wins = (len(ppg)   - PPG_WIN) // PPG_STRIDE + 1
    n_acc_wins = (len(acc_x) - ACC_WIN) // ACC_STRIDE + 1
    n_windows  = min(n_ppg_wins, n_acc_wins)

    print(f"  Extracting {n_windows} windows...")

    rows = []
    for i in range(n_windows):
        ppg_w = ppg  [i*PPG_STRIDE : i*PPG_STRIDE + PPG_WIN]
        ax_w  = acc_x[i*ACC_STRIDE : i*ACC_STRIDE + ACC_WIN]
        ay_w  = acc_y[i*ACC_STRIDE : i*ACC_STRIDE + ACC_WIN]
        az_w  = acc_z[i*ACC_STRIDE : i*ACC_STRIDE + ACC_WIN]

        # Motion artifact detection
        motion_rms = detect_motion_artifacts(ax_w, ay_w, az_w)
        flagged    = motion_rms > MOTION_THRESHOLD

        feats = {}
        feats.update(extract_ppg_hrv_features(ppg_w))
        feats.update(extract_acc_features_emotibit(ax_w, ay_w, az_w))
        feats['window_idx']  = i
        feats['subject_id']  = subject_id
        feats['motion_rms']  = motion_rms
        feats['motion_flag'] = flagged

        rows.append(feats)

    return pd.DataFrame(rows)


# ── Per-subject Normalization ──────────────────────────────────────────────────
def normalize_emotibit(df: pd.DataFrame) -> pd.DataFrame:
    df       = df.copy()
    available = [c for c in FEATURE_COLS if c in df.columns]
    baseline  = df.iloc[0][available]
    df[available] = df[available] - baseline
    print(f"  Normalization applied using window 0 as calm baseline")
    return df


# ── Train Hexoskin RF ──────────────────────────────────────────────────────────
def train_hexoskin_model():
    df = pd.read_csv(MASTER_CSV)
    df = df.dropna(subset=FEATURE_COLS)

    for user_id in df['user_id'].unique():
        user_mask = df['user_id'] == user_id
        calm_mask = user_mask & (df['label'] == 0)
        if calm_mask.sum() == 0:
            continue
        baseline_mean = df.loc[calm_mask, FEATURE_COLS].mean()
        df.loc[user_mask, FEATURE_COLS] = (
            df.loc[user_mask, FEATURE_COLS] - baseline_mean
        )

    df['binary_label'] = (df['label'] > 0).astype(int)
    X = df[FEATURE_COLS].values
    y = df['binary_label'].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        min_samples_leaf=2, class_weight='balanced',
        random_state=RANDOM_STATE, n_jobs=-1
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
    raw = load_emotibit(PPG_PATH, ACC_PATH)

    print("\n" + "="*55)
    print("STEP 2 — Preprocessing EmotiBit signals")
    print("="*55)
    clean = preprocess_emotibit(raw)

    print("\n" + "="*55)
    print("STEP 3 — Feature extraction")
    print("="*55)
    emo_df = extract_emotibit_features(clean, SUBJECT)
    nan_count = emo_df[FEATURE_COLS].isnull().any(axis=1).sum()
    print(f"  Total windows     : {len(emo_df)}")
    print(f"  NaN windows       : {nan_count}")
    print(f"  Motion flagged    : {emo_df['motion_flag'].sum()}")
    emo_df = emo_df.dropna(subset=FEATURE_COLS)
    print(f"  Clean windows     : {len(emo_df)}")

    print("\n" + "="*55)
    print("STEP 4 — Per-subject normalization")
    print("="*55)
    emo_df = normalize_emotibit(emo_df)

    print("\n" + "="*55)
    print("STEP 5 — Training RF on Hexoskin data")
    print("="*55)
    rf, scaler = train_hexoskin_model()

    print("\n" + "="*55)
    print("STEP 6 — Inference on EmotiBit")
    print("="*55)
    X_emo    = emo_df[FEATURE_COLS].values
    X_emo_sc = scaler.transform(X_emo)
    preds    = rf.predict(X_emo_sc)
    probs    = rf.predict_proba(X_emo_sc)

    emo_df['prediction']  = preds
    emo_df['prob_calm']   = probs[:, 0]
    emo_df['prob_stress'] = probs[:, 1]
    emo_df['label_text']  = emo_df['prediction'].map({0:'CALM', 1:'STRESS'})

    print(f"\n{'Window':<10} {'Label':<10} {'P(calm)':<12} "
          f"{'P(stress)':<12} {'Motion RMS':<12} {'Flagged'}")
    print("-" * 62)
    for _, row in emo_df.iterrows():
        flag = '⚠️' if row['motion_flag'] else ''
        print(f"  {int(row['window_idx']):<8} "
              f"  {row['label_text']:<8} "
              f"  {row['prob_calm']:.3f}       "
              f"  {row['prob_stress']:.3f}       "
              f"  {row['motion_rms']:.4f}      "
              f"  {flag}")

    stress_pct = (preds == 1).mean() * 100
    calm_pct   = (preds == 0).mean() * 100
    flagged_pct = emo_df['motion_flag'].mean() * 100

    print(f"\nSummary:")
    print(f"  Total windows   : {len(preds)}")
    print(f"  Calm            : {(preds==0).sum()} ({calm_pct:.1f}%)")
    print(f"  Stress          : {(preds==1).sum()} ({stress_pct:.1f}%)")
    print(f"  Motion flagged  : {emo_df['motion_flag'].sum()} "
          f"({flagged_pct:.1f}%) — treat predictions with caution")