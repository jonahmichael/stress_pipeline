# extract_drivedb_features.py

import wfdb
import numpy as np
import pandas as pd
import os
import sys
sys.path.append(r'D:\stress_pipeline')

from scipy.signal import butter, sosfiltfilt, find_peaks, welch
from scipy.interpolate import interp1d
from label_drivedb_v2 import SEGMENT_TABLE, make_label_array, LABEL_MAP

data_dir = r'D:\stress_pipeline\data\stress-recognition-in-automobile-drivers-1.0.0'

WINDOW_SEC  = 60
OVERLAP     = 0.5
STEP_SEC    = int(WINDOW_SEC * (1 - OVERLAP))


# ── Filters ───────────────────────────────────────────────────────────────────

def bandpass(x, low, high, fs, order=4):
    nyq = fs / 2
    high = min(high, nyq * 0.95)   # clamp to 95% of Nyquist
    low  = max(low,  0.001)        # safety floor for low
    if low >= high:
        raise ValueError(f"Invalid band: low={low}, high={high}, fs={fs}")
    sos = butter(order, [low/nyq, high/nyq], btype='band', output='sos')
    return sosfiltfilt(sos, x)

def lowpass(x, cutoff, fs, order=4):
    nyq = fs / 2
    cutoff = min(cutoff, nyq * 0.95)   # clamp to 95% of Nyquist
    sos = butter(order, cutoff/nyq, btype='low', output='sos')
    return sosfiltfilt(sos, x)


# ── ECG → IBI → HRV ──────────────────────────────────────────────────────────

def ecg_to_hrv(ecg_seg, fs):
    ecg_f = bandpass(ecg_seg, 0.5, 40.0, fs)
    peaks, _ = find_peaks(ecg_f, distance=int(fs*0.33), prominence=np.std(ecg_f)*0.5)

    if len(peaks) < 4:
        return dict(hr_mean=np.nan, ibi_mean=np.nan, rmssd=np.nan,
                    pnn50=np.nan, lf_hf_ratio=np.nan)

    ibi_ms = np.diff(peaks) / fs * 1000
    valid  = (ibi_ms > 333) & (ibi_ms < 1500)
    ibi_ms = ibi_ms[valid]

    if len(ibi_ms) < 3:
        return dict(hr_mean=np.nan, ibi_mean=np.nan, rmssd=np.nan,
                    pnn50=np.nan, lf_hf_ratio=np.nan)

    hr_mean  = 60000 / ibi_ms.mean()
    ibi_mean = ibi_ms.mean()
    diff_ibi = np.diff(ibi_ms)
    rmssd    = np.sqrt(np.mean(diff_ibi**2))
    pnn50    = np.mean(np.abs(diff_ibi) > 50) * 100

    # LF/HF
    lf_hf = np.nan
    try:
        t_ibi = np.cumsum(ibi_ms) / 1000.0
        t_ibi -= t_ibi[0]
        if t_ibi[-1] > 10:
            fs_ibi    = 4.0
            t_uni     = np.arange(0, t_ibi[-1], 1/fs_ibi)
            ibi_uni   = interp1d(t_ibi, ibi_ms, bounds_error=False,
                                  fill_value='extrapolate')(t_uni)
            freqs, psd = welch(ibi_uni, fs=fs_ibi,
                               nperseg=min(len(ibi_uni), 64))
            lf = psd[(freqs>=0.04)&(freqs<0.15)].sum()
            hf = psd[(freqs>=0.15)&(freqs<0.40)].sum()
            lf_hf = lf/hf if hf > 0 else np.nan
    except Exception:
        pass

    return dict(hr_mean=hr_mean, ibi_mean=ibi_mean,
                rmssd=rmssd, pnn50=pnn50, lf_hf_ratio=lf_hf)


# ── GSR → EDA features ────────────────────────────────────────────────────────

def gsr_to_eda_features(gsr_seg, fs):
    if np.std(gsr_seg) < 1e-6:
        return dict(scr_count=0, scr_amp_mean=0.0,
                    scr_amp_max=0.0, scl_mean=0.0, scl_slope=0.0)

    eda = lowpass(gsr_seg, 1.0, fs)

    # tonic via 20s moving average
    win = min(int(fs * 20), len(eda))
    pad = np.pad(eda, (win//2, win//2), mode='edge')
    scl = np.convolve(pad, np.ones(win)/win, mode='valid')[:len(eda)]
    scr = eda - scl

    # SCR peaks
    peaks, props = find_peaks(scr,
                               distance=int(fs*1.0),
                               height=np.std(scr)*0.3)
    scr_count    = len(peaks)
    scr_amp_mean = float(props['peak_heights'].mean()) if scr_count > 0 else 0.0
    scr_amp_max  = float(props['peak_heights'].max())  if scr_count > 0 else 0.0

    t     = np.arange(len(scl)) / fs
    slope = float(np.polyfit(t, scl, 1)[0])

    return dict(scr_count=scr_count, scr_amp_mean=scr_amp_mean,
                scr_amp_max=scr_amp_max, scl_mean=float(scl.mean()),
                scl_slope=slope)


# ── IMU proxy from ECG/RESP ───────────────────────────────────────────────────

def imu_proxy_features(rec, sig_names, seg_slice):
    """
    DriveDB has no IMU. Use RESP as motion proxy.
    Return neutral IMU features so feature vector stays 15-dimensional.
    """
    if 'RESP' in sig_names:
        idx  = sig_names.index('RESP')
        resp = rec.p_signal[seg_slice, idx]
        resp = np.nan_to_num(resp)
        activity_mag    = float(np.std(resp))
        jerk_var        = float(np.var(np.diff(resp)))
        orient_stability= float(1.0 / (1.0 + np.var(resp)))
    else:
        activity_mag     = 1.0
        jerk_var         = 0.0
        orient_stability = 0.5

    return dict(activity_magnitude=activity_mag,
                jerk_variance=jerk_var,
                orientation_stability=orient_stability)


# ── Per-window feature extraction ─────────────────────────────────────────────

def extract_window_features(rec, sig_names, start, end, fs):
    seg = slice(start, end)

    # pick best GSR channel
    gsr = None
    for ch in ['hand GSR', 'hand GSr', 'foot GSR']:
        if ch in sig_names:
            g = rec.p_signal[seg, sig_names.index(ch)]
            if np.nanstd(g) > 0.01:
                gsr = np.nan_to_num(g)
                break
    if gsr is None:
        return None

    # ECG
    if 'ECG' not in sig_names:
        return None
    ecg = np.nan_to_num(rec.p_signal[seg, sig_names.index('ECG')])

    hrv_feats = ecg_to_hrv(ecg, fs)
    eda_feats = gsr_to_eda_features(gsr, fs)
    imu_feats = imu_proxy_features(rec, sig_names, seg)

    return {**eda_feats, **hrv_feats, **imu_feats,
            'ppg_quality_score' : 1.0,   # ECG is high quality
            'motion_contaminated': 0}


# ── Main loop ─────────────────────────────────────────────────────────────────

def process_all_records():
    all_features = []
    win_samples  = None

    for rec_id in SEGMENT_TABLE:
        path = os.path.join(data_dir, rec_id)
        try:
            rec = wfdb.rdrecord(path)
        except Exception as e:
            print(f'{rec_id}: failed to load — {e}')
            continue

        fs         = rec.fs
        sig_names  = rec.sig_name
        n_samples  = rec.sig_len
        win_s      = int(WINDOW_SEC * fs)
        step_s     = int(STEP_SEC   * fs)
        labels     = make_label_array(rec_id, n_samples, fs)

        n_windows  = 0
        n_skipped  = 0

        for start in range(0, n_samples - win_s, step_s):
            end        = start + win_s
            win_labels = labels[start:end]

            # skip unlabeled or mixed windows
            unique = np.unique(win_labels[win_labels >= 0])
            if len(unique) != 1:
                n_skipped += 1
                continue

            label = int(unique[0])
            # binary: 0=calm (rest+highway), 1=stress (city)
            binary_label = 1 if label == 2 else 0

            feats = extract_window_features(rec, sig_names, start, end, fs)
            if feats is None:
                n_skipped += 1
                continue

            feats['label_3class'] = label
            feats['label_binary'] = binary_label
            feats['record']       = rec_id
            feats['t_start_min']  = round(start / fs / 60, 2)
            all_features.append(feats)
            n_windows += 1

        print(f'{rec_id:<12} : {n_windows} windows extracted, '
              f'{n_skipped} skipped')

    df = pd.DataFrame(all_features)
    print(f'\nTotal windows : {len(df)}')
    print(f'Label balance : \n{df["label_binary"].value_counts()}')
    print(f'NaN counts    : \n{df.isnull().sum()[df.isnull().sum()>0]}')
    return df


if __name__ == '__main__':
    df = process_all_records()
    out_path = r'D:\stress_pipeline\data\drivedb_features.csv'
    df.to_csv(out_path, index=False)
    print(f'\nSaved to {out_path}')