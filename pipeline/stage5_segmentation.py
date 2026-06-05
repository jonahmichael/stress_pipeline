# pipeline/stage5_segmentation.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import *
from pipeline.stage1_quality import run_stage1
from pipeline.stage2_filtering import run_stage2
from pipeline.stage3_artifacts import run_stage3
from pipeline.stage4_decomposition import run_stage4


def build_feature_vector(stage4_out):
    """
    Assemble the final flat feature vector for XGBoost.
    One vector per session window.
    """
    hrv  = stage4_out['hrv_features']
    scr  = stage4_out['scr_features']
    scl  = stage4_out['scl_features']
    imu  = stage4_out['imu_features']
    val  = stage4_out['validation']

    # motion contamination as numeric feature
    motion_flag = 1 if stage4_out['motion_contaminated'] else 0

    # ppg quality as numeric
    ppg_q_map = {'good': 1.0, 'acceptable': 0.6, 'poor': 0.2,
                 'insufficient_peaks': 0.0, 'insufficient_valid_ibis': 0.0,
                 'unknown': 0.0}
    ppg_quality_score = ppg_q_map.get(hrv.get('ppg_quality', 'unknown'), 0.0)

    features = {
        # EDA features
        'scr_count'            : scr['scr_count'],
        'scr_amp_mean'         : scr['scr_amp_mean'],
        'scr_amp_max'          : scr['scr_amp_max'],
        'scl_mean'             : scl['scl_mean'],
        'scl_slope'            : scl['scl_slope'],

        # PPG / HRV features
        'hr_mean'              : hrv.get('hr_mean',     np.nan),
        'ibi_mean'             : hrv.get('ibi_mean',    np.nan),
        'rmssd'                : hrv.get('rmssd',       np.nan),
        'pnn50'                : hrv.get('pnn50',       np.nan),
        'lf_hf_ratio'          : hrv.get('lf_hf_ratio', np.nan),

        # IMU features
        'activity_magnitude'   : imu['activity_magnitude'],
        'jerk_variance'        : imu['jerk_variance'],
        'orientation_stability': imu['orientation_stability'],

        # Quality / reliability flags
        'ppg_quality_score'    : ppg_quality_score,
        'motion_contaminated'  : motion_flag,
    }

    return features


def zscore_normalize(feature_vector, baseline_stats=None):
    """
    Z-score normalize features.
    If baseline_stats provided: normalize relative to baseline session.
    Otherwise: normalize relative to this window's own values (no-op for
    single window — meaningful when you have multiple windows).

    baseline_stats: dict of {feature: (mean, std)}
    Returns: normalized dict, and stats used
    """
    if baseline_stats is None:
        # single window — return as-is, just flag it
        print('  No baseline stats provided — returning raw features')
        return feature_vector, None

    normalized = {}
    for k, v in feature_vector.items():
        if k in baseline_stats and not isinstance(v, str):
            mean, std = baseline_stats[k]
            normalized[k] = (v - mean) / (std + 1e-9) if std > 0 else 0.0
        else:
            normalized[k] = v

    return normalized, baseline_stats


def print_feature_vector(features, label='Feature Vector'):
    print(f'\n── {label} ──')
    print(f'  {"Feature":<28}  {"Value"}')
    print(f'  {"-"*45}')
    for k, v in features.items():
        if isinstance(v, float):
            print(f'  {k:<28}  {v:.6f}')
        else:
            print(f'  {k:<28}  {v}')


def run_stage5(stage4_out):
    print('\n=== STAGE 5: Feature Assembly & Normalization ===\n')

    # build feature vector
    features = build_feature_vector(stage4_out)
    print_feature_vector(features, 'Raw Features')

    # normalize (no baseline yet — will apply when multi-session)
    features_norm, _ = zscore_normalize(features, baseline_stats=None)

    # summary
    n_features = len(features)
    n_nan = sum(1 for v in features.values()
                if isinstance(v, float) and np.isnan(v))

    print(f'\n── Summary ──')
    print(f'  Total features   : {n_features}')
    print(f'  NaN features     : {n_nan}  '
          f'{"(expected — PPG poor quality)" if n_nan > 0 else ""}')
    print(f'  Ready for model  : {n_nan == 0}')

    if n_nan > 0:
        nan_keys = [k for k, v in features.items()
                    if isinstance(v, float) and np.isnan(v)]
        print(f'  NaN keys         : {nan_keys}')
        print(f'  Action           : XGBoost handles NaN natively — no imputation needed')

    stage5_out = {
        **stage4_out,
        'features_raw'  : features,
        'features_norm' : features_norm,
        'n_features'    : n_features,
        'n_nan'         : n_nan,
    }

    print('\nStage 5 complete. Output keys:', list(stage5_out.keys()))
    return stage5_out


if __name__ == '__main__':
    s1 = run_stage1()
    s2 = run_stage2(s1)
    s3 = run_stage3(s2)
    s4 = run_stage4(s3)
    s5 = run_stage5(s4)