# models/threshold_stress.py

import numpy as np
import json
import os

# ── Physiological stress thresholds ──────────────────────────────────────────
#
# Each feature has three zones:
#   CALM   : value is within normal resting range
#   STRESS : value has shifted in the stress direction
#   NaN    : feature unavailable — excluded from scoring
#
# Sources:
#   HR, RMSSD, pNN50  : Task Force of ESC/NASPE (1996) HRV standards
#   SCL, SCR          : Boucsein (2012) Electrodermal Activity
#   LF/HF             : Pagani et al. (1986)

THRESHOLDS = {
    'hr_mean'     : {'calm_range': (40,  85),  'stress_thresh': 90,   'dir': 'up'},
    'rmssd'       : {'calm_range': (20, 100),  'stress_thresh': 15,   'dir': 'down'},
    'pnn50'       : {'calm_range': (15, 100),  'stress_thresh': 10,   'dir': 'down'},
    'lf_hf_ratio' : {'calm_range': (0,   2.5), 'stress_thresh': 3.0,  'dir': 'up'},
    'scl_mean'    : {'calm_range': (0,  20.0), 'stress_thresh': None, 'dir': 'up'},
    'scr_count'   : {'calm_range': (0,    5),  'stress_thresh': 6,    'dir': 'up'},
}

STRESS_VOTE_THRESHOLD = 2

BASELINE_PATH = r'D:\stress_pipeline\models\baseline_stats.json'


def save_baseline(features_dict, path=BASELINE_PATH):
    baseline = {
        'scl_baseline'  : features_dict.get('scl_mean',  None),
        'hr_baseline'   : features_dict.get('hr_mean',   None),
        'rmssd_baseline': features_dict.get('rmssd',     None),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(baseline, f, indent=2)
    print(f'  [BASELINE] Saved → {path}')
    return baseline


def load_baseline(path=BASELINE_PATH):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def predict_stress(features_dict, baseline=None):
    """
    Rule-based stress detection using a voting system.

    Each available feature casts one vote:
        +1  = stress zone
         0  = calm zone or nan

    If votes >= STRESS_VOTE_THRESHOLD → STRESS
    Otherwise → CALM

    Returns
    -------
    label      : int    0 = CALM, 1 = STRESS
    prob       : float  votes / available_features  (confidence proxy)
    detail     : dict   per-feature verdict for logging
    """
    if baseline is None:
        baseline = load_baseline()

    votes  = 0
    avail  = 0
    detail = {}

    # ── HR ────────────────────────────────────────────────────────
    hr = features_dict.get('hr_mean', np.nan)
    if not _is_nan(hr):
        avail += 1
        if baseline and baseline.get('hr_baseline'):
            delta = hr - baseline['hr_baseline']
            vote  = 1 if delta > 5 else 0   # >5 bpm above personal baseline
            detail['hr_mean'] = (
                f'{hr:.1f} bpm  (Δ={delta:+.1f})  '
                f'{"⚠ STRESS" if vote else "✓ calm"}'
            )
        else:
            t    = THRESHOLDS['hr_mean']
            vote = 1 if hr > t['stress_thresh'] else 0
            detail['hr_mean'] = (
                f'{hr:.1f} bpm  '
                f'{"⚠ STRESS" if vote else "✓ calm"}'
            )
        votes += vote

    # ── RMSSD ─────────────────────────────────────────────────────
    rmssd = features_dict.get('rmssd', np.nan)
    if not _is_nan(rmssd):
        avail += 1
        if baseline and baseline.get('rmssd_baseline'):
            delta = rmssd - baseline['rmssd_baseline']
            # RMSSD drops under stress — drop > 15ms = stress vote
            vote  = 1 if delta < -15 else 0
            detail['rmssd'] = (
                f'{rmssd:.1f} ms  (Δ={delta:+.1f})  '
                f'{"⚠ STRESS" if vote else "✓ calm"}'
            )
        else:
            t    = THRESHOLDS['rmssd']
            vote = 1 if rmssd < t['stress_thresh'] else 0
            detail['rmssd'] = (
                f'{rmssd:.1f} ms  '
                f'{"⚠ STRESS" if vote else "✓ calm"}'
            )
        votes += vote

    # ── pNN50 ─────────────────────────────────────────────────────
    pnn50 = features_dict.get('pnn50', np.nan)
    if not _is_nan(pnn50):
        avail += 1
        t    = THRESHOLDS['pnn50']
        vote = 1 if pnn50 < t['stress_thresh'] else 0
        detail['pnn50'] = (
            f'{pnn50:.1f}%  '
            f'{"⚠ STRESS" if vote else "✓ calm"}'
        )
        votes += vote

    # ── LF/HF ─────────────────────────────────────────────────────
    lf_hf = features_dict.get('lf_hf_ratio', np.nan)
    if not _is_nan(lf_hf):
        avail += 1
        t    = THRESHOLDS['lf_hf_ratio']
        vote = 1 if lf_hf > t['stress_thresh'] else 0
        detail['lf_hf_ratio'] = (
            f'{lf_hf:.3f}  '
            f'{"⚠ STRESS" if vote else "✓ calm"}'
        )
        votes += vote

    # ── SCL (EDA tonic) ───────────────────────────────────────────
    scl = features_dict.get('scl_mean', np.nan)
    if not _is_nan(scl):
        avail += 1
        if baseline and baseline.get('scl_baseline') is not None:
            scl_base = baseline['scl_baseline']
            if scl_base <= 0:
                # baseline invalid — fallback to absolute threshold
                vote = 1 if scl > 0.5 else 0
                detail['scl_mean'] = (
                    f'{scl:.4f} µS  '
                    f'(baseline invalid — absolute check)  '
                    f'{"⚠ STRESS" if vote else "✓ calm"}'
                )
            else:
                delta = scl - scl_base
                pct   = 100 * delta / (scl_base + 1e-9)
                vote  = 1 if pct > 20 else 0
                detail['scl_mean'] = (
                    f'{scl:.4f} µS  (Δ={pct:+.1f}%)  '
                    f'{"⚠ STRESS" if vote else "✓ calm"}'
                )
        else:
            # no baseline — abstain
            avail -= 1
            detail['scl_mean'] = (
                f'{scl:.4f} µS  (no baseline — abstain)'
            )
            vote = 0
        votes += vote

    # ── SCR count ─────────────────────────────────────────────────
    scr = features_dict.get('scr_count', np.nan)
    if not _is_nan(scr):
        avail += 1
        t    = THRESHOLDS['scr_count']
        vote = 1 if scr > t['stress_thresh'] else 0
        detail['scr_count'] = (
            f'{scr}  '
            f'{"⚠ STRESS" if vote else "✓ calm"}'
        )
        votes += vote

    # ── Decision ──────────────────────────────────────────────────
    # if avail == 0:
    #     label   = 0
    #     prob    = 0.0
    #     verdict = 'UNKNOWN — no features available'
    # else:
    #     prob    = votes / avail
    #     label   = 1 if (votes >= STRESS_VOTE_THRESHOLD and prob > 0.3) else 0
    #     verdict = 'STRESS' if label == 1 else 'CALM'
    
    if avail == 0:
        label      = 0
        prob       = 0.0
        verdict    = 'UNKNOWN — no features available'
    else:
        label      = 1 if votes >= STRESS_VOTE_THRESHOLD else 0
        # confidence = fraction of features agreeing WITH the assigned label
        # STRESS: how many voted stress / total available
        # CALM  : how many voted calm  / total available
        if label == 1:
            prob = votes / avail
        else:
            prob = (avail - votes) / avail
        verdict = 'STRESS' if label == 1 else 'CALM'

    # ── Print ─────────────────────────────────────────────────────
    print(f'\n  {"─"*52}')
    print(f'  RULE-BASED STRESS DETECTION')
    print(f'  {"─"*52}')
    print(f'  {"Feature":<18}  {"Verdict"}')
    print(f'  {"─"*52}')
    for feat, desc in detail.items():
        print(f'  {feat:<18}  {desc}')
    if avail == 0:
        print(f'  (no features available)')
    print(f'  {"─"*52}')
    print(f'  Stress votes  : {votes} / {avail} features')
    print(f'  Label         : {verdict}')
    print(f'  Confidence    : {prob:.2f}  '
          f'({"stress" if label == 1 else "calm"} agreement)')
    print(f'  Result        : {verdict}')
    print(f'  {"─"*52}')

    return label, prob, detail


def _is_nan(v):
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return True