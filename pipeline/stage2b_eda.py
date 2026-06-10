# pipeline/stage2b_eda.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *
from scipy.signal import butter, sosfiltfilt
from pipeline.stage0_alignment import run_stage0
from pipeline.stage1_motion import run_stage1
from pipeline.stage2a_ppg import run_stage2a


def butter_lowpass(data, cutoff, fs, order=4):
    nyq = fs / 2
    sos = butter(order, cutoff / nyq, btype='low', output='sos')
    return sosfiltfilt(sos, data)


def compute_edaqi(eda, temp_1, temp_2, motion_mask, window_times,
                  fs, window_sec=5.0, temp_thresh=0.5):
    """
    Gashi et al. EDAQI per 5s window.
    Three artifact sources:
      SA   — shape artifact (fast drops in EDA)
      TR_M — motion (from Stage 1 motion mask)
      TR_T — temperature rate of change
    Weights: w1=0.5, w2=0.4, w3=0.1
    Window quality: EDAQI >= 60 = good
    """
    win         = int(window_sec * fs)
    w1, w2, w3  = 0.5, 0.4, 0.1
    n_windows   = len(motion_mask)

    edaqi_scores = []
    good_mask    = []

    for i in range(n_windows):
        start   = i * win
        end     = min(start + win, len(eda))
        seg_eda = eda[start:end]

        # ── Shape artifact (SA) ───────────────────────────────────
        d1        = np.diff(seg_eda) * fs
        fast_drop = np.sum(d1 < -0.05) / max(len(d1), 1)
        SA        = min(1.0, fast_drop)

        # ── Temperature artifact (TR_T) ───────────────────────────
        t1_seg = temp_1[start:end]
        t2_seg = temp_2[start:end]
        dt1    = abs(float(t1_seg.max() - t1_seg.min())) if len(t1_seg) > 1 else 0.0
        dt2    = abs(float(t2_seg.max() - t2_seg.min())) if len(t2_seg) > 1 else 0.0
        TR_T   = 1.0 if (dt1 > temp_thresh or dt2 > temp_thresh) else 0.0

        # ── Motion artifact (TR_M) ────────────────────────────────
        TR_M = 1.0 if motion_mask[i] else 0.0

        score = 100.0 - (w1 * SA * 100 + w2 * TR_M * 100 + w3 * TR_T * 100)
        score = float(np.clip(score, 0.0, 100.0))

        edaqi_scores.append(score)
        good_mask.append(score >= 60.0)

    edaqi_scores = np.array(edaqi_scores)
    good_mask    = np.array(good_mask, dtype=bool)

    n_bad  = int((~good_mask).sum())
    n_good = int(good_mask.sum())

    print(f'\n  [EDAQI] Windows assessed   : {n_windows}  ({window_sec}s each)')
    print(f'          Mean EDAQI score   : {edaqi_scores.mean():.1f} / 100')
    print(f'          Good windows (≥60) : {n_good} / {n_windows}')
    print(f'          Bad windows        : {n_bad}')
    print(f'\n  {"Win":<5}  {"Start(s)":>8}  {"EDAQI":>7}  {"SA":>5}  '
          f'{"TR_M":>5}  {"TR_T":>5}  {"Status"}')
    print(f'  {"-"*55}')

    for i in range(n_windows):
        start     = i * win
        end       = min(start + win, len(eda))
        seg_eda   = eda[start:end]
        d1        = np.diff(seg_eda) * fs
        fast_drop = np.sum(d1 < -0.05) / max(len(d1), 1)
        SA_p      = min(1.0, fast_drop)
        TR_M_p    = 1.0 if motion_mask[i] else 0.0
        t1_seg    = temp_1[start:end]
        t2_seg    = temp_2[start:end]
        dt1       = abs(float(t1_seg.max() - t1_seg.min())) if len(t1_seg) > 1 else 0.0
        dt2       = abs(float(t2_seg.max() - t2_seg.min())) if len(t2_seg) > 1 else 0.0
        TR_T_p    = 1.0 if (dt1 > temp_thresh or dt2 > temp_thresh) else 0.0
        status    = 'good ✓' if good_mask[i] else 'BAD ⚠'
        print(f'  {i:<5}  {window_times[i]:>8.1f}  '
              f'{edaqi_scores[i]:>7.1f}  {SA_p:>5.2f}  '
              f'{TR_M_p:>5.0f}  {TR_T_p:>5.0f}  {status}')

    print(f'  {"-"*55}')
    return edaqi_scores, good_mask


def interpolate_bad_windows(eda, good_mask, fs, window_sec=5.0):
    """
    Linearly interpolate over bad EDAQI windows.
    Clean windows are untouched.
    """
    win       = int(window_sec * fs)
    eda_clean = eda.copy()
    clean_idx = []
    bad_idx   = []

    for i, good in enumerate(good_mask):
        start = i * win
        end   = min(start + win, len(eda))
        if good:
            clean_idx.extend(range(start, end))
        else:
            bad_idx.extend(range(start, end))

    if bad_idx and clean_idx:
        clean_idx = np.array(clean_idx)
        bad_idx   = np.array(bad_idx)
        eda_clean[bad_idx] = np.interp(
            bad_idx, clean_idx, eda[clean_idx]
        )

    corr = float(np.corrcoef(eda, eda_clean)[0, 1]) if len(eda) > 1 else 1.0
    print(f'\n  [INTERP] Bad windows interpolated : {int((~good_mask).sum())}')
    print(f'           Morphology check          : '
          f'corr(pre, post) = {corr:.5f}  '
          f'{"✓ OK" if corr > 0.95 else "⚠ large correction"}')

    return eda_clean


def build_bateman_atom(fs, t_rise=1.0, t_decay=4.0, duration=10.0):
    """
    Bateman bi-exponential impulse response — models one SCR event.
    h(t) = exp(-t/t_decay) - exp(-t/t_rise)
    Normalized to unit peak amplitude.
    """
    t    = np.arange(0, duration, 1.0 / fs)
    h    = np.exp(-t / t_decay) - np.exp(-t / t_rise)
    h    = np.maximum(h, 0.0)
    peak = h.max()
    if peak > 0:
        h = h / peak
    return h


def bomp_decompose(eda_filt, fs, min_amp=0.05, n_atoms=20):
    """
    Batch Orthogonal Matching Pursuit (BOMP) decomposition.
    Fits a dictionary of time-shifted Bateman atoms to the EDA signal.

    Key fix: SCL floored at 0 — tonic component cannot be negative.
    Negative SCL means BOMP over-subtracted phasic components,
    which breaks the delta-based SCL stress rule downstream.

    Returns:
        scr_signal : phasic component (sum of fitted atoms)
        scl_signal : tonic component (EDA - SCR, floored at 0)
        scr_events : list of (time_s, amplitude) per detected SCR
    """
    atom     = build_bateman_atom(fs)
    atom_len = len(atom)
    n        = len(eda_filt)

    residual   = eda_filt.copy()
    scr_signal = np.zeros(n)
    scr_events = []

    for _ in range(n_atoms):
        # Cross-correlate residual with atom to find best position
        best_pos  = 0
        best_corr = -np.inf

        for pos in range(0, n - atom_len, int(fs * 0.5)):
            seg  = residual[pos:pos + atom_len]
            corr = float(np.dot(seg, atom))
            if corr > best_corr:
                best_corr = corr
                best_pos  = pos

        if best_corr <= 0:
            break

        # Amplitude: least squares fit of atom at best_pos
        seg = residual[best_pos:best_pos + atom_len]
        amp = float(np.dot(seg, atom) / (np.dot(atom, atom) + 1e-10))

        if amp < min_amp:
            break

        # Subtract fitted atom from residual
        end          = min(best_pos + atom_len, n)
        contribution = amp * atom[:end - best_pos]
        residual[best_pos:end]   -= contribution
        scr_signal[best_pos:end] += contribution

        scr_events.append((float(best_pos / fs), round(amp, 5)))

    # Tonic = EDA - phasic  (floor at 0 — SCL cannot be negative)
    scl_signal = eda_filt - scr_signal
    scl_signal = np.maximum(scl_signal, 0.0)

    print(f'\n  [BOMP]  Atoms fitted           : {len(scr_events)}')
    print(f'          SCR events (≥{min_amp} µS) : {len(scr_events)}')
    if scr_events:
        amps = [e[1] for e in scr_events]
        print(f'          Amp range              : '
              f'[{min(amps):.4f}, {max(amps):.4f}] µS')
        print(f'          Event times (s)        : '
              f'{[round(e[0],1) for e in scr_events]}')

    return scr_signal, scl_signal, scr_events


def extract_eda_features(scl_signal, scr_events, time, fs):
    """
    Extract EDA features from decomposed components.
    """
    scl_mean  = float(np.mean(scl_signal))
    scl_slope = 0.0
    if len(scl_signal) > 1:
        t_norm    = np.arange(len(scl_signal)) / fs
        coeffs    = np.polyfit(t_norm, scl_signal, 1)
        scl_slope = float(coeffs[0])

    scr_count    = len(scr_events)
    amps         = [e[1] for e in scr_events]
    scr_amp_mean = float(np.mean(amps)) if amps else 0.0
    scr_amp_max  = float(np.max(amps))  if amps else 0.0

    return {
        'scl_mean'    : scl_mean,
        'scl_slope'   : scl_slope,
        'scr_count'   : scr_count,
        'scr_amp_mean': scr_amp_mean,
        'scr_amp_max' : scr_amp_max,
    }


def run_stage2b(stage2a_out):
    print('\n' + '='*60)
    print('  STAGE 2B: EDA Pipeline → EDA Features')
    print('='*60)

    fs           = stage2a_out['fs']
    eda          = stage2a_out['eda']
    temp_1       = stage2a_out['temp_1']
    temp_2       = stage2a_out['temp_2']
    motion_mask  = stage2a_out['motion_mask']
    window_times = stage2a_out['window_times']
    time         = stage2a_out['time']

    # ── Step 1: EDAQI ─────────────────────────────────────────────
    edaqi_scores, good_mask = compute_edaqi(
        eda, temp_1, temp_2, motion_mask, window_times, fs
    )

    # ── Step 2: Interpolate bad windows ──────────────────────────
    eda_interp = interpolate_bad_windows(eda, good_mask, fs)

    # ── Step 3: Lowpass filter at 1 Hz ───────────────────────────
    eda_filt = butter_lowpass(eda_interp, cutoff=1.0, fs=fs, order=4)

    print(f'\n  [LP]    Lowpass @ 1 Hz  (order=4)')
    print(f'          Raw  range : [{eda.min():.5f}, {eda.max():.5f}] µS')
    print(f'          Filt range : [{eda_filt.min():.5f}, {eda_filt.max():.5f}] µS')

    # ── Step 4: BOMP decomposition ────────────────────────────────
    scr_signal, scl_signal, scr_events = bomp_decompose(eda_filt, fs)

    # ── Step 5: Feature extraction ────────────────────────────────
    eda_features = extract_eda_features(scl_signal, scr_events, time, fs)

    print(f'\n  [EDA Features]')
    print(f'          scl_mean     : {eda_features["scl_mean"]:.5f} µS')
    print(f'          scl_slope    : {eda_features["scl_slope"]:.6f} µS/s')
    print(f'          scr_count    : {eda_features["scr_count"]}')
    print(f'          scr_amp_mean : {eda_features["scr_amp_mean"]:.5f} µS')
    print(f'          scr_amp_max  : {eda_features["scr_amp_max"]:.5f} µS')

    print('\n  Stage 2B complete.')
    print('='*60)

    return {
        **stage2a_out,
        'eda_filt'    : eda_filt,
        'eda_interp'  : eda_interp,
        'scr_signal'  : scr_signal,
        'scl_signal'  : scl_signal,
        'scr_events'  : scr_events,
        'edaqi_scores': edaqi_scores,
        'edaqi_good'  : good_mask,
        'eda_features': eda_features,
    }


if __name__ == '__main__':
    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)