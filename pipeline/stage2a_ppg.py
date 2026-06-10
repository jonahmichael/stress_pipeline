# pipeline/stage2a_ppg.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *
from scipy.signal import butter, sosfiltfilt, welch
from pipeline.stage0_alignment import run_stage0
from pipeline.stage1_motion import run_stage1


def butter_bandpass(data, low, high, fs, order=3):
    nyq  = fs / 2
    high = min(high, nyq - 0.1)
    sos  = butter(order, [low / nyq, high / nyq], btype='band', output='sos')
    return sosfiltfilt(sos, data - np.mean(data))


def svd_motion_removal(ir, red, green, motion_mask, window_times, fs):
    """
    Lee et al. SVD-based motion removal.
    For each motion-flagged 5s window:
      1. Stack IR, Red, Green into 3×N matrix
      2. SVD decompose
      3. Zero singular vectors correlated with motion reference
      4. Reconstruct clean signal
    Clean windows are passed through untouched.
    """
    win       = int(5.0 * fs)
    green_out = green.copy()

    for i, (flagged, t) in enumerate(zip(motion_mask, window_times)):
        start = i * win
        end   = min(start + win, len(green))
        seg   = np.vstack([
            ir[start:end],
            red[start:end],
            green[start:end],
        ]).astype(float)   # (3, win)

        if not flagged:
            continue       # clean window — pass through untouched

        # SVD
        try:
            U, S, Vt = np.linalg.svd(seg, full_matrices=False)
        except np.linalg.LinAlgError:
            continue

        # Motion reference: mean of all three channels (common-mode = motion)
        motion_ref = seg.mean(axis=0)
        motion_ref = motion_ref / (np.linalg.norm(motion_ref) + 1e-9)

        # Correlate each right-singular vector with motion reference
        corr = np.array([
            abs(float(np.corrcoef(Vt[j], motion_ref)[0, 1]))
            for j in range(Vt.shape[0])
        ])

        # Zero out components with correlation > 0.7
        S_clean = S.copy()
        for j, c in enumerate(corr):
            if c > 0.7:
                S_clean[j] = 0.0

        # Reconstruct — take green channel (row 2)
        seg_clean    = (U * S_clean) @ Vt
        green_out[start:end] = seg_clean[2]

    n_cleaned = int(motion_mask.sum())
    print(f'\n  [SVD]   Motion windows cleaned : {n_cleaned}')
    print(f'          Correlation threshold   : 0.7')
    print(f'          Morphology check        : '
          f'corr(pre, post) = '
          f'{np.corrcoef(green, green_out)[0,1]:.5f}')

    return green_out


def detect_peaks_heartpy(ppg, fs):
    """
    HeartPy peak detection on cleaned, bandpassed PPG.
    Returns peak indices and working_data dict.
    """
    import heartpy as hp
    try:
        wd, m = hp.process(ppg, sample_rate=fs)
        peaks = np.array(wd['peaklist'], dtype=int)
        print(f'\n  [PEAKS] HeartPy detected       : {len(peaks)} peaks')
        return peaks, wd, m
    except Exception as e:
        print(f'\n  [PEAKS] HeartPy failed ({e}) — falling back to scipy')
        from scipy.signal import find_peaks as sp_peaks
        min_dist   = int(fs * 0.33)
        p2p        = np.percentile(ppg, 95) - np.percentile(ppg, 5)
        prominence = max(0.08 * p2p, 0.1)
        peaks, _   = sp_peaks(ppg, distance=min_dist, prominence=prominence)
        print(f'          Scipy fallback peaks    : {len(peaks)}')
        return peaks, None, None


def clean_rr_intervals(peaks, fs):
    """
    1. Remove physiologically impossible IBIs (<300ms or >2000ms)
    2. Remove ectopic beats (>20% deviation from local median RR)
    Returns: clean peak indices, clean IBI array (ms)
    """
    if len(peaks) < 2:
        return peaks, np.array([])

    ibi_ms    = np.diff(peaks) / fs * 1000.0
    valid     = (ibi_ms >= 300) & (ibi_ms <= 2000)
    ibi_clean = ibi_ms[valid]
    peaks_mid = peaks[:-1][valid]

    # Ectopic removal — 20% deviation from local median (window=5 beats)
    if len(ibi_clean) > 5:
        keep = np.ones(len(ibi_clean), dtype=bool)
        for i in range(len(ibi_clean)):
            lo = max(0, i - 2)
            hi = min(len(ibi_clean), i + 3)
            local_med = np.median(ibi_clean[lo:hi])
            if abs(ibi_clean[i] - local_med) / (local_med + 1e-9) > 0.20:
                keep[i] = False
        ibi_clean  = ibi_clean[keep]
        peaks_mid  = peaks_mid[keep]

    n_removed = len(ibi_ms) - len(ibi_clean)
    print(f'\n  [RR]    Raw IBIs               : {len(ibi_ms)}')
    print(f'          Removed (impossible+ectopic): {n_removed}')
    print(f'          Clean IBIs             : {len(ibi_clean)}')
    if len(ibi_clean) > 0:
        print(f'          IBI range              : '
              f'[{ibi_clean.min():.0f}, {ibi_clean.max():.0f}] ms')

    return peaks_mid, ibi_clean


def extract_hrv_features(ibi_ms, fs_rr=4.0):
    """
    Compute HRV features from clean IBI series.
    LF/HF via Welch on uniformly resampled RR tachogram.
    """
    if len(ibi_ms) < 4:
        return {k: np.nan for k in
                ['hr_mean', 'rmssd', 'pnn50', 'lf_hf_ratio']}

    hr_mean = float(np.mean(60000.0 / ibi_ms))
    rmssd   = float(np.sqrt(np.mean(np.diff(ibi_ms) ** 2)))
    pnn50   = float(100.0 * np.mean(np.abs(np.diff(ibi_ms)) > 50))

    # Resample RR onto uniform 4 Hz grid for spectral analysis
    t_rr     = np.cumsum(ibi_ms) / 1000.0
    t_rr    -= t_rr[0]
    t_uni    = np.arange(0, t_rr[-1], 1.0 / fs_rr)
    rr_uni   = np.interp(t_uni, t_rr, ibi_ms)

    lf_hf = np.nan
    if len(rr_uni) >= 16:
        freqs, psd = welch(rr_uni, fs=fs_rr,
                           nperseg=min(len(rr_uni), 64))
        lf  = psd[(freqs >= 0.04) & (freqs < 0.15)].sum()
        hf  = psd[(freqs >= 0.15) & (freqs < 0.40)].sum()
        lf_hf = float(lf / (hf + 1e-10))

    return {
        'hr_mean'    : hr_mean,
        'rmssd'      : rmssd,
        'pnn50'      : pnn50,
        'lf_hf_ratio': lf_hf,
    }


def run_stage2a(stage1_out):
    print('\n' + '='*60)
    print('  STAGE 2A: PPG Pipeline → HR Features')
    print('='*60)

    fs           = stage1_out['fs']
    motion_mask  = stage1_out['motion_mask']
    window_times = stage1_out['window_times']

    # ── Step 1: Bandpass 0.5–4 Hz ────────────────────────────────
    ir_bp  = butter_bandpass(stage1_out['ppg_ir'],    0.5, 4.0, fs)
    red_bp = butter_bandpass(stage1_out['ppg_red'],   0.5, 4.0, fs)
    grn_bp = butter_bandpass(stage1_out['ppg_green'], 0.5, 4.0, fs)

    print(f'\n  [BP]    Bandpass 0.5–4 Hz (order=3)')
    print(f'          Green std  : {grn_bp.std():.4f}')
    print(f'          Green range: [{grn_bp.min():.1f}, {grn_bp.max():.1f}]')

    # ── Step 2: SVD motion removal ────────────────────────────────
    grn_clean = svd_motion_removal(
        ir_bp, red_bp, grn_bp, motion_mask, window_times, fs
    )

    # ── Normalize ─────────────────────────────────────────────────
    std = grn_clean.std()
    if std > 0:
        grn_norm = (grn_clean - grn_clean.mean()) / std
    else:
        grn_norm = grn_clean.copy()

    print(f'\n  [NORM]  Post-SVD std   : {grn_norm.std():.4f}')

    # ── Step 3: Peak detection ────────────────────────────────────
    peaks, wd, m = detect_peaks_heartpy(grn_norm, fs)

    # ── Step 4: RR cleaning ───────────────────────────────────────
    peaks_clean, ibi_clean = clean_rr_intervals(peaks, fs)

    # ── Step 5: HRV feature extraction ───────────────────────────
    hrv = extract_hrv_features(ibi_clean)

    print(f'\n  [HRV]   hr_mean      : '
          f'{hrv["hr_mean"]:.1f} bpm' if not np.isnan(hrv["hr_mean"])
          else '\n  [HRV]   hr_mean      : n/a')
    print(f'          rmssd        : '
          f'{hrv["rmssd"]:.2f} ms' if not np.isnan(hrv["rmssd"])
          else '          rmssd        : n/a')
    print(f'          pnn50        : '
          f'{hrv["pnn50"]:.1f}%' if not np.isnan(hrv["pnn50"])
          else '          pnn50        : n/a')
    print(f'          lf_hf_ratio  : '
          f'{hrv["lf_hf_ratio"]:.3f}' if not np.isnan(hrv["lf_hf_ratio"])
          else '          lf_hf_ratio  : n/a')

    print('\n  Stage 2A complete.')
    print('='*60)

    return {
        **stage1_out,
        'ppg_green_bp'   : grn_bp,       # after bandpass, before SVD
        'ppg_green_clean': grn_norm,      # after SVD + normalize
        'ppg_peaks'      : peaks_clean,
        'ibi_ms'         : ibi_clean,
        'hrv_features'   : hrv,
    }


if __name__ == '__main__':
    s0 = run_stage0()
    s1 = run_stage1(s0)
    s2a = run_stage2a(s1)