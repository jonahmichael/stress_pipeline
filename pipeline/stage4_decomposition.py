# pipeline/stage4_decomposition.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *
from pipeline.stage1_quality import run_stage1
from pipeline.stage2_filtering import run_stage2
from pipeline.stage3_artifacts import run_stage3


# ── EDA DECOMPOSITION ─────────────────────────────────────────────────────────

def decompose_eda(eda_clean, fs=FS_EDA):
    """
    Decompose EDA into tonic (SCL) and phasic (SCR) components.
    Uses a simple moving-average baseline for SCL, then SCR = EDA - SCL.
    Falls back gracefully if cvxEDA is not installed.
    """
    try:
        import cvxeda
        # cvxEDA expects signal in seconds, mean-subtracted
        yn = (eda_clean - eda_clean.mean()) / eda_clean.std()
        delta = 1.0 / fs
        [r, p, t, l, d, e, obj] = cvxeda.cvxEDA(yn, delta)
        scr = r        # phasic
        scl = t + l    # tonic
        method = 'cvxEDA'
    except Exception:
        # fallback: moving average for tonic, residual for phasic
        window = int(fs * 20)   # 20-second window for tonic
        if window > len(eda_clean):
            window = len(eda_clean)
        # pad and compute moving average
        pad    = np.pad(eda_clean, (window//2, window//2), mode='edge')
        scl    = np.convolve(pad, np.ones(window)/window, mode='valid')
        scl    = scl[:len(eda_clean)]
        scr    = eda_clean - scl
        method = 'moving-average fallback'

    print(f'EDA decomposition method : {method}')
    print(f'  SCL range : {scl.min():.6f} -> {scl.max():.6f}')
    print(f'  SCR range : {scr.min():.6f} -> {scr.max():.6f}')
    print(f'  SCR std   : {scr.std():.6f}')
    return scl, scr


def extract_scr_features(scr, fs=FS_EDA, min_amplitude=0.0001):
    """
    Detect SCR peaks and extract:
        scr_count     : number of responses
        scr_amp_mean  : mean amplitude
        scr_amp_max   : max amplitude
        scl_slope     : linear trend of tonic
    """
    from scipy.signal import find_peaks

    # peak detection — min distance 1 second, min height = min_amplitude
    peaks, props = find_peaks(scr,
                              distance=int(fs * 1.0),
                              height=min_amplitude)

    scr_count    = len(peaks)
    scr_amp_mean = float(np.mean(props['peak_heights'])) if scr_count > 0 else 0.0
    scr_amp_max  = float(np.max(props['peak_heights']))  if scr_count > 0 else 0.0

    print(f'  SCR peaks detected : {scr_count}')
    print(f'  SCR amp mean       : {scr_amp_mean:.6f}')
    print(f'  SCR amp max        : {scr_amp_max:.6f}')

    return {
        'scr_count'    : scr_count,
        'scr_amp_mean' : scr_amp_mean,
        'scr_amp_max'  : scr_amp_max,
        'scr_peak_idx' : peaks,
    }


def extract_scl_features(scl, fs=FS_EDA):
    """SCL mean and linear slope."""
    t = np.arange(len(scl)) / fs
    slope = float(np.polyfit(t, scl, 1)[0])
    mean  = float(scl.mean())
    print(f'  SCL mean  : {mean:.6f}')
    print(f'  SCL slope : {slope:.8f}  µS/sec')
    return {'scl_mean': mean, 'scl_slope': slope}


# ── PPG DECOMPOSITION ─────────────────────────────────────────────────────────

def detect_ppg_peaks(ppg, fs=FS_PPG):
    """Detect systolic peaks in cleaned PPG."""
    from scipy.signal import find_peaks

    # min distance = 60/180 bpm = 0.33s, max = 60/40 bpm = 1.5s
    min_dist = int(fs * 0.33)
    peaks, _ = find_peaks(ppg, distance=min_dist, prominence=PPG_PEAK_PROMINENCE)
    return peaks


def extract_hrv_features(ppg, fs=FS_PPG):
    """
    Extract HR and HRV features from cleaned PPG.
    Returns dict of features + validation metrics.
    """
    peaks = detect_ppg_peaks(ppg, fs)
    n_peaks = len(peaks)

    print(f'PPG peaks detected : {n_peaks}')

    if n_peaks < 3:
        print('  WARNING: too few peaks for HRV analysis')
        return {
            'hr_mean'    : np.nan,
            'ibi_mean'   : np.nan,
            'ibi_cv'     : np.nan,
            'rmssd'      : np.nan,
            'pnn50'      : np.nan,
            'lf_hf_ratio': np.nan,
            'ppg_quality': 'insufficient_peaks',
        }

    # IBI in milliseconds
    ibi_ms = np.diff(peaks) / fs * 1000

    # physiological plausibility filter
    valid = (ibi_ms > 333) & (ibi_ms < 1500)   # 40–180 bpm
    n_invalid = (~valid).sum()
    if n_invalid > 0:
        print(f'  Removed {n_invalid} implausible IBIs')
    ibi_ms = ibi_ms[valid]

    if len(ibi_ms) < 2:
        print('  WARNING: not enough valid IBIs after filtering')
        return {
            'hr_mean': np.nan, 'ibi_mean': np.nan, 'ibi_cv': np.nan,
            'rmssd': np.nan, 'pnn50': np.nan, 'lf_hf_ratio': np.nan,
            'ppg_quality': 'insufficient_valid_ibis',
        }

    hr_mean  = float(60000 / ibi_ms.mean())
    ibi_mean = float(ibi_ms.mean())
    ibi_cv   = float(ibi_ms.std() / ibi_ms.mean())   # coefficient of variation

    # RMSSD
    diff_ibi = np.diff(ibi_ms)
    rmssd    = float(np.sqrt(np.mean(diff_ibi ** 2)))

    # pNN50
    pnn50 = float(np.mean(np.abs(diff_ibi) > 50) * 100)

    # LF/HF via Welch on IBI series
    lf_hf = compute_lf_hf(ibi_ms, fs_ibi=4.0)

    # quality assessment
    if ibi_cv < 0.10:
        quality = 'good'
    elif ibi_cv < 0.20:
        quality = 'acceptable'
    else:
        quality = 'poor'

    print(f'  HR mean    : {hr_mean:.1f} bpm')
    print(f'  IBI mean   : {ibi_mean:.1f} ms')
    print(f'  IBI CV     : {ibi_cv:.3f}  → quality={quality}')
    print(f'  RMSSD      : {rmssd:.2f} ms')
    print(f'  pNN50      : {pnn50:.1f} %')
    print(f'  LF/HF      : {lf_hf:.3f}')

    return {
        'hr_mean'    : hr_mean,
        'ibi_mean'   : ibi_mean,
        'ibi_cv'     : ibi_cv,
        'rmssd'      : rmssd,
        'pnn50'      : pnn50,
        'lf_hf_ratio': lf_hf,
        'ppg_quality': quality,
    }


def compute_lf_hf(ibi_ms, fs_ibi=4.0):
    """
    Interpolate IBI to uniform grid, then Welch PSD, then LF/HF ratio.
    LF: 0.04–0.15 Hz, HF: 0.15–0.4 Hz
    """
    from scipy.signal import welch
    from scipy.interpolate import interp1d

    if len(ibi_ms) < 4:
        return np.nan

    # time axis for IBI samples (cumulative sum)
    t_ibi = np.cumsum(ibi_ms) / 1000.0   # seconds
    t_ibi -= t_ibi[0]

    duration = t_ibi[-1]
    if duration < 10:
        print('  LF/HF: session too short for reliable estimate')
        return np.nan

    # interpolate to uniform grid at fs_ibi Hz
    t_uniform = np.arange(0, duration, 1.0 / fs_ibi)
    interp_fn = interp1d(t_ibi, ibi_ms, kind='linear',
                         bounds_error=False, fill_value='extrapolate')
    ibi_uniform = interp_fn(t_uniform)

    # Welch PSD
    nperseg = min(len(ibi_uniform), 64)
    freqs, psd = welch(ibi_uniform, fs=fs_ibi, nperseg=nperseg)

    lf = psd[(freqs >= 0.04) & (freqs < 0.15)].sum()
    hf = psd[(freqs >= 0.15) & (freqs < 0.40)].sum()

    return float(lf / hf) if hf > 0 else np.nan


# ── IMU FUSION ────────────────────────────────────────────────────────────────

def extract_imu_features(accel, gyro, acc_mag, fs=FS_IMU):
    """
    Extract motion features from IMU.
    Jerk = rate of change of acceleration.
    """
    # jerk magnitude
    jerk = np.diff(acc_mag) * fs
    jerk_var = float(np.var(jerk))

    # activity intensity
    activity_mag = float(acc_mag.mean())

    # orientation stability (gyro magnitude variance)
    gyro_mag = np.sqrt((gyro ** 2).sum(axis=1))
    orient_stability = float(1.0 / (1.0 + gyro_mag.var()))

    print(f'IMU features:')
    print(f'  activity magnitude   : {activity_mag:.4f} g')
    print(f'  jerk variance        : {jerk_var:.4f}')
    print(f'  orientation stability: {orient_stability:.6f}')

    return {
        'activity_magnitude'   : activity_mag,
        'jerk_variance'        : jerk_var,
        'orientation_stability': orient_stability,
    }


# ── VALIDATION REPORT ─────────────────────────────────────────────────────────

def build_validation_report(hrv_feats, scr_feats, scl_feats, imu_feats,
                             stage3_out):
    """
    Summarize cleaning quality across all signals.
    """
    report = {}

    # PPG quality
    report['ppg_quality']          = hrv_feats.get('ppg_quality', 'unknown')
    report['ibi_cv']               = hrv_feats.get('ibi_cv', np.nan)
    report['hr_plausible']         = (
        40 <= hrv_feats.get('hr_mean', 0) <= 180
        if not np.isnan(hrv_feats.get('hr_mean', np.nan)) else False
    )

    # EDA quality
    report['scr_count']            = scr_feats['scr_count']
    report['eda_range_ok']         = (
        0.001 <= stage3_out['eda_clean'].mean() <= 20.0
    )

    # Motion
    report['motion_contaminated']  = stage3_out['motion_contaminated']
    report['orientation_stability']= imu_feats['orientation_stability']

    # Overall
    issues = []
    if report['ppg_quality'] == 'poor':
        issues.append('poor PPG quality')
    if not report['hr_plausible']:
        issues.append('implausible HR')
    if not report['eda_range_ok']:
        issues.append('EDA out of range')
    if report['motion_contaminated']:
        issues.append('motion contamination')

    report['issues']       = issues
    report['overall_ok']   = len(issues) == 0

    print('\n── Validation Report ──')
    for k, v in report.items():
        if k != 'issues':
            print(f'  {k:<28} : {v}')
    if issues:
        print(f'  issues                       : {issues}')
    else:
        print('  No issues detected ✓')

    return report


# ── MAIN ──────────────────────────────────────────────────────────────────────

def run_stage4(stage3_out):
    print('\n=== STAGE 4: Decomposition & Feature Extraction ===\n')

    # EDA
    print('── EDA ──')
    scl, scr = decompose_eda(stage3_out['eda_clean'])
    scr_feats = extract_scr_features(scr)
    scl_feats = extract_scl_features(scl)

    # PPG
    print('\n── PPG ──')
    hrv_feats = extract_hrv_features(stage3_out['ppg_ir_clean'])

    # IMU
    print('\n── IMU ──')
    imu_feats = extract_imu_features(
        stage3_out['accel'],
        stage3_out['gyro'],
        stage3_out['acc_mag'],
    )

    # Validation
    validation = build_validation_report(
        hrv_feats, scr_feats, scl_feats, imu_feats, stage3_out
    )

    stage4_out = {
        **stage3_out,
        'scl'           : scl,
        'scr'           : scr,
        'scr_features'  : scr_feats,
        'scl_features'  : scl_feats,
        'hrv_features'  : hrv_feats,
        'imu_features'  : imu_feats,
        'validation'    : validation,
    }

    print('\nStage 4 complete. Output keys:', list(stage4_out.keys()))
    return stage4_out


if __name__ == '__main__':
    s1 = run_stage1()
    s2 = run_stage2(s1)
    s3 = run_stage3(s2)
    s4 = run_stage4(s3)