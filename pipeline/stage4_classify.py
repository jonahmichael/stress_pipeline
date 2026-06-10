# pipeline/stage4_classify.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models'))
from pipeline.stage0_alignment import run_stage0
from pipeline.stage1_motion import run_stage1
from pipeline.stage2a_ppg import run_stage2a
from pipeline.stage2b_eda import run_stage2b
from pipeline.stage3_baseline import run_stage3
from models.threshold_stress import predict_stress, load_baseline


def assemble_features(stage3_out):
    """
    Merge HRV and EDA features into a single flat dict
    ready for predict_stress().
    """
    hrv      = stage3_out['hrv_features']
    eda_feat = stage3_out['eda_features']

    features = {
        # ── PPG / HRV ─────────────────────────────────────────────
        'hr_mean'     : hrv.get('hr_mean',      np.nan),
        'rmssd'       : hrv.get('rmssd',         np.nan),
        'pnn50'       : hrv.get('pnn50',         np.nan),
        'lf_hf_ratio' : hrv.get('lf_hf_ratio',  np.nan),
        # ── EDA ───────────────────────────────────────────────────
        'scl_mean'    : eda_feat.get('scl_mean',  np.nan),
        'scr_count'   : eda_feat.get('scr_count', np.nan),
    }

    return features


def print_feature_summary(features):
    print(f'\n  {"─"*50}')
    print(f'  Assembled Feature Vector')
    print(f'  {"─"*50}')
    print(f'  {"Feature":<20}  {"Value":>12}')
    print(f'  {"─"*50}')
    for k, v in features.items():
        if isinstance(v, float) and np.isnan(v):
            val_str = 'n/a'
        elif isinstance(v, float):
            val_str = f'{v:.4f}'
        else:
            val_str = str(v)
        print(f'  {k:<20}  {val_str:>12}')
    print(f'  {"─"*50}')


def run_stage4(stage3_out):
    print('\n' + '='*60)
    print('  STAGE 4: Feature Assembly & Classification')
    print('='*60)

    # ── Assemble features ─────────────────────────────────────────
    features = assemble_features(stage3_out)
    print_feature_summary(features)

    # ── Load baseline ─────────────────────────────────────────────
    baseline = stage3_out.get('baseline')
    if baseline is None:
        baseline = load_baseline()

    if baseline:
        print(f'\n  [BASELINE] Loaded:')
        for k, v in baseline.items():
            val_str = f'{v:.5f}' if isinstance(v, float) else str(v)
            print(f'             {k:<20} : {val_str}')
    else:
        print(f'\n  [BASELINE] ⚠ No baseline found — SCL delta rule will abstain')

    # ── Classify ──────────────────────────────────────────────────
    print(f'\n  [CLASSIFY] Running predict_stress() ...')
    label, prob, detail = predict_stress(features, baseline=baseline)

    # ── Final result ──────────────────────────────────────────────
    result_str = '🔴 STRESS' if label == 1 else '🟢 CALM'
    print(f'\n  {"="*50}')
    print(f'  FINAL RESULT  :  {result_str}')
    print(f'  Confidence    :  {prob:.2f}')
    print(f'  {"="*50}')

    print('\n  Stage 4 complete.')
    print('='*60)

    return {
        **stage3_out,
        'features'   : features,
        'label'      : label,
        'confidence' : prob,
        'detail'     : detail,
    }


if __name__ == '__main__':
    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)
    s3  = run_stage3(s2b)
    s4  = run_stage4(s3)