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
from pipeline.stage5_lda_classify import predict_stress_lda


def assemble_features(stage3_out):
    hrv      = stage3_out['hrv_features']
    eda_feat = stage3_out['eda_features']
    return {
        'hr_mean'     : hrv.get('hr_mean',      np.nan),
        'rmssd'       : hrv.get('rmssd',         np.nan),
        'pnn50'       : hrv.get('pnn50',         np.nan),
        'lf_hf_ratio' : hrv.get('lf_hf_ratio',  np.nan),
        'scl_mean'    : eda_feat.get('scl_mean',  np.nan),
        'scr_count'   : eda_feat.get('scr_count', np.nan),
    }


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

    features = assemble_features(stage3_out)
    print_feature_summary(features)

    baseline = stage3_out.get('baseline')
    if baseline is None:
        baseline = load_baseline()

    if baseline:
        print(f'\n  [BASELINE] Loaded:')
        for k, v in baseline.items():
            val_str = f'{v:.5f}' if isinstance(v, float) else str(v)
            print(f'             {k:<20} : {val_str}')
    else:
        print(f'\n  [BASELINE] Warning: No baseline found')

    # Threshold classifier
    print(f'\n  [CLASSIFY] Running predict_stress() ...')
    label, prob, detail = predict_stress(features, baseline=baseline)

    # # LDA classifier
    # print(f'\n  [CLASSIFY] Running predict_stress_lda() ...')
    # try:
    #     lda_label, lda_conf, lda_detail = predict_stress_lda(features, baseline=baseline)
    # except FileNotFoundError:
    #     lda_label, lda_conf, lda_detail = None, None, {'reason': 'lda_model.npz not found — run train/train_lda.py first'}

    # result_str = 'STRESS' if label == 1 else 'CALM'
    # lda_str    = lda_label.upper() if lda_label else 'N/A'
    # print(f'\n  {"="*50}')
    # print(f'  THRESHOLD  :  {result_str}  (conf {prob:.2f})')
    # if lda_conf is not None:
    #     print(f'  LDA        :  {lda_str}  (conf {lda_conf:.2f})')
    # else:
    #     print(f'  LDA        :  {lda_str}')
    # print(f'  {"="*50}')

    # print('\n  Stage 4 complete.')
    # print('='*60)
    
    # LDA classifier
    print(f'\n  [CLASSIFY] Running predict_stress_lda() ...')
    try:
        lda_label, lda_conf, lda_detail = predict_stress_lda(features, baseline=baseline)
    except FileNotFoundError:
        lda_label, lda_conf, lda_detail = None, None, {'reason': 'lda_model.npz not found — run train/train_lda.py first'}

    result_str = 'STRESS' if label == 1 else 'CALM'
    lda_str    = lda_label.upper() if lda_label else 'N/A'
    print(f'\n  {"="*50}')
    print(f'  THRESHOLD  :  {result_str}  (conf {prob:.2f})')
    if lda_conf is not None:
        print(f'  LDA        :  {lda_str}  (conf {lda_conf:.2f})')
    else:
        print(f'  LDA        :  {lda_str}')
    print(f'  {"="*50}')

    # return {
    #     **stage3_out,
    #     'features'   : features,
    #     'label'      : label,
    #     'confidence' : prob,
    #     'detail'     : detail,
    #     'lda_label'  : lda_label,
    #     'lda_conf'   : lda_conf,
    #     'lda_detail' : lda_detail,
    # }
    
    return {
        **stage3_out,
        'features'   : features,
        'label'      : label,
        'confidence' : prob,
        'detail'     : detail,
    }


if __name__ == '__main__':
    from pipeline.stage5_lda_classify import run_stage5
    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)
    s3  = run_stage3(s2b)
    s4  = run_stage4(s3)
    s5  = run_stage5(s4)