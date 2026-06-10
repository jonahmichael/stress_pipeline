# agent/context_builder.py

import json
import os
import numpy as np
import datetime
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


# ── Interpretation tables ─────────────────────────────────────────────────────

def _interpret_hr(hr):
    if hr is None: return 'unavailable'
    if hr < 60:    return 'low (bradycardia range)'
    if hr < 80:    return 'normal resting'
    if hr < 100:   return 'elevated'
    if hr < 120:   return 'high — significant elevation'
    return 'very high — possible tachycardia'


def _interpret_rmssd(rmssd):
    if rmssd is None: return 'unavailable'
    if rmssd < 15:    return 'very low HRV — strong stress indicator'
    if rmssd < 30:    return 'low HRV — stress likely'
    if rmssd < 50:    return 'moderate HRV — mild stress possible'
    if rmssd < 100:   return 'normal HRV — relaxed state'
    return 'high HRV — very relaxed or measurement artifact'


def _interpret_pnn50(pnn50):
    if pnn50 is None: return 'unavailable'
    if pnn50 < 10:    return 'very low — strong parasympathetic suppression'
    if pnn50 < 20:    return 'low — reduced vagal tone'
    if pnn50 < 40:    return 'moderate — mild stress possible'
    return 'normal — good parasympathetic activity'


def _interpret_lf_hf(lf_hf):
    if lf_hf is None: return 'unavailable'
    if lf_hf < 1.0:   return 'parasympathetic dominance — calm'
    if lf_hf < 2.0:   return 'balanced autonomic tone'
    if lf_hf < 3.0:   return 'mild sympathetic dominance'
    return 'strong sympathetic dominance — stress indicator'


def _interpret_scl(scl, scl_baseline=None):
    if scl is None: return 'unavailable'
    if scl_baseline and scl_baseline > 0:
        pct = 100 * (scl - scl_baseline) / (scl_baseline + 1e-9)
        if pct > 50:   return f'strongly elevated (+{pct:.0f}% above baseline)'
        if pct > 20:   return f'elevated (+{pct:.0f}% above baseline)'
        if pct > 0:    return f'slightly elevated (+{pct:.0f}% above baseline)'
        return f'at or below baseline ({pct:.0f}%)'
    if scl < 0.1:  return 'very low — possible poor electrode contact'
    if scl < 2.0:  return 'low tonic arousal'
    if scl < 10.0: return 'moderate tonic arousal'
    return 'high tonic arousal'


def _interpret_scr(scr_count):
    if scr_count is None: return 'unavailable'
    if scr_count == 0:    return 'no phasic responses detected'
    if scr_count <= 3:    return 'low phasic activity — calm'
    if scr_count <= 6:    return 'moderate phasic activity'
    if scr_count <= 12:   return 'elevated phasic activity — stress likely'
    return 'high phasic activity — strong stress indicator'


def _signal_quality(ppg_snr_mean, edaqi_mean, motion_pct):
    issues = []
    score  = 100

    if ppg_snr_mean < -5:
        issues.append(f'PPG SNR low ({ppg_snr_mean:.1f} dB)')
        score -= 30
    elif ppg_snr_mean < 0:
        issues.append(f'PPG SNR marginal ({ppg_snr_mean:.1f} dB)')
        score -= 15

    if edaqi_mean < 70:
        issues.append(f'EDA quality low (EDAQI {edaqi_mean:.0f}/100)')
        score -= 30
    elif edaqi_mean < 85:
        issues.append(f'EDA quality marginal (EDAQI {edaqi_mean:.0f}/100)')
        score -= 10

    if motion_pct > 30:
        issues.append(f'High motion contamination ({motion_pct:.0f}%)')
        score -= 25
    elif motion_pct > 10:
        issues.append(f'Some motion detected ({motion_pct:.0f}%)')
        score -= 10

    score = max(0, score)

    if score >= 75:   quality = 'good'
    elif score >= 50: quality = 'acceptable'
    else:             quality = 'poor'

    return quality, score, issues


def _safe(v, decimals=3):
    """Round floats safely, return None for NaN/None."""
    if v is None:
        return None
    try:
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, decimals)
    except (TypeError, ValueError):
        return None


# ── Main builder ──────────────────────────────────────────────────────────────

def build_context(stage4_out, baseline=None, session_label='unknown'):
    """
    Takes Stage 4 output dict → structured context JSON.
    This is the contract consumed by all downstream agent phases.

    Parameters
    ----------
    stage4_out    : dict — output from pipeline/stage4_classify.py
    baseline      : dict — loaded baseline_stats.json (optional)
    session_label : str  — 'baseline' or 'stress' or timestamp

    Returns
    -------
    context : dict  (also saved to agent/context_<session_label>.json)
    """
    features = stage4_out.get('features', {})
    hrv      = stage4_out.get('hrv_features', {})
    eda_feat = stage4_out.get('eda_features', {})
    detail   = stage4_out.get('detail', {})

    # ── Raw features with units ───────────────────────────────────
    hr       = _safe(features.get('hr_mean'))
    rmssd    = _safe(features.get('rmssd'))
    pnn50    = _safe(features.get('pnn50'))
    lf_hf    = _safe(features.get('lf_hf_ratio'))
    scl      = _safe(features.get('scl_mean'))
    scr      = features.get('scr_count')
    scr      = int(scr) if scr is not None else None

    scl_base = _safe(baseline.get('scl_baseline')) if baseline else None
    hr_base  = _safe(baseline.get('hr_baseline'))  if baseline else None

    raw_features = {
        'hr_mean'     : {'value': hr,    'unit': 'bpm',  'baseline': hr_base},
        'rmssd'       : {'value': rmssd, 'unit': 'ms',   'baseline': _safe(baseline.get('rmssd_baseline')) if baseline else None},
        'pnn50'       : {'value': pnn50, 'unit': '%',    'baseline': None},
        'lf_hf_ratio' : {'value': lf_hf, 'unit': None,   'baseline': None},
        'scl_mean'    : {'value': scl,   'unit': 'µS',   'baseline': scl_base},
        'scr_count'   : {'value': scr,   'unit': 'events', 'baseline': None},
    }

    # ── Human-readable interpretations ────────────────────────────
    interpretations = {
        'hr_mean'     : _interpret_hr(hr),
        'rmssd'       : _interpret_rmssd(rmssd),
        'pnn50'       : _interpret_pnn50(pnn50),
        'lf_hf_ratio' : _interpret_lf_hf(lf_hf),
        'scl_mean'    : _interpret_scl(scl, scl_base),
        'scr_count'   : _interpret_scr(scr),
    }

    # ── Signal quality ────────────────────────────────────────────
    ppg_snr_mean = _safe(stage4_out.get('ppg_snr', np.array([0])).mean())
    edaqi_mean   = _safe(stage4_out.get('edaqi_scores', np.array([100])).mean())
    motion_mask  = stage4_out.get('motion_mask', np.array([]))
    motion_pct   = round(100.0 * motion_mask.sum() / max(len(motion_mask), 1), 1)

    quality, quality_score, quality_issues = _signal_quality(
        ppg_snr_mean or 0, edaqi_mean or 100, motion_pct
    )

    # ── Warnings ──────────────────────────────────────────────────
    warnings = list(quality_issues)

    nan_features = [k for k, v in raw_features.items()
                    if v['value'] is None]
    if nan_features:
        warnings.append(f'Missing features: {", ".join(nan_features)}')

    if scl is not None and scl < 0.1:
        warnings.append('EDA values very low — check electrode contact')

    if hr is not None and hr > 120:
        warnings.append('HR > 120 bpm — verify sensor placement or check for arrhythmia')

    # ── Verdict summary ───────────────────────────────────────────
    label      = int(stage4_out.get('label', 0))
    confidence = _safe(stage4_out.get('confidence', 0.0))
    votes      = sum(1 for v in detail.values() if '⚠ STRESS' in str(v))
    total      = len(detail)

    verdict = {
        'label'         : label,
        'result'        : 'STRESS' if label == 1 else 'CALM',
        'confidence'    : confidence,
        'stress_votes'  : votes,
        'total_features': total,
        'per_feature'   : {k: str(v) for k, v in detail.items()},
    }

    # ── Assemble context ──────────────────────────────────────────
    context = {
        'session_label'  : session_label,
        'timestamp'      : datetime.datetime.now().isoformat(),
        'raw_features'   : raw_features,
        'interpretations': interpretations,
        'signal_quality' : {
            'overall'  : quality,
            'score'    : quality_score,
            'ppg_snr'  : ppg_snr_mean,
            'edaqi'    : edaqi_mean,
            'motion_pct': motion_pct,
            'issues'   : quality_issues,
        },
        'warnings'       : warnings,
        'verdict'        : verdict,
        'baseline_used'  : baseline is not None,
    }

    # ── Save ──────────────────────────────────────────────────────
    agent_dir = os.path.join(os.path.dirname(__file__))
    os.makedirs(agent_dir, exist_ok=True)

    out_path = os.path.join(agent_dir, f'context_{session_label}.json')
    with open(out_path, 'w') as f:
        json.dump(context, f, indent=2)

    print(f'\n  [CONTEXT] Built → {out_path}')
    print(f'  [CONTEXT] Quality   : {quality} ({quality_score}/100)')
    print(f'  [CONTEXT] Result    : {verdict["result"]} '
          f'({votes}/{total} features)')
    if warnings:
        print(f'  [CONTEXT] Warnings  : {len(warnings)}')
        for w in warnings:
            print(f'             → {w}')

    return context


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    from pipeline.stage0_alignment import run_stage0
    from pipeline.stage1_motion    import run_stage1
    from pipeline.stage2a_ppg      import run_stage2a
    from pipeline.stage2b_eda      import run_stage2b
    from pipeline.stage3_baseline  import run_stage3
    from pipeline.stage4_classify  import run_stage4
    from models.threshold_stress   import load_baseline

    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)
    s3  = run_stage3(s2b)
    s4  = run_stage4(s3)

    baseline = load_baseline()
    context  = build_context(s4, baseline=baseline, session_label='test')

    print('\n── Context JSON preview ──')
    print(json.dumps(context, indent=2))