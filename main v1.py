# main.py

import json
import numpy as np
from pipeline.stage1_quality   import run_stage1
from pipeline.stage2_filtering import run_stage2
from pipeline.stage3_artifacts import run_stage3
from pipeline.stage4_decomposition import run_stage4
from pipeline.stage5_segmentation  import run_stage5
from pipeline.plot_window       import plot_ppg_window
from models.xgboost_stress      import predict_single


class NaNEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def _divider(char='─', width=60):
    print(char * width)


def run_pipeline(window_id=0, plot=True, plot_dir='plots', verbose=True):
    """
    Run all 5 pipeline stages for one session window.

    Parameters
    ----------
    window_id : int   used in plot filename and terminal header
    plot      : bool  save PPG plot after Stage 5
    plot_dir  : str   folder for saved plots
    verbose   : bool  print stage banners (stages print their own detail)
    """

    if verbose:
        print()
        _divider('═')
        print(f'  STRESS PIPELINE   —   Window {window_id}')
        _divider('═')

    # ── Stages ────────────────────────────────────────────────────
    s1 = run_stage1()
    s2 = run_stage2(s1)
    s3 = run_stage3(s2)
    s4 = run_stage4(s3)
    s5 = run_stage5(s4)

    # ── Plot ──────────────────────────────────────────────────────
    if plot:
        plot_ppg_window(s5, save_dir=plot_dir, window_id=window_id)

    # ── Stress classification ──────────────────────────────────────
    features   = s5['features_raw']
    validation = s5['validation']

    if verbose:
        print()
        _divider('═')
        print('  STRESS CLASSIFICATION')
        _divider('─')

    label, prob = predict_single(features)

    if verbose:
        if validation['issues']:
            print(f'  ⚠  Signal issues present — confidence may be lower')
            for iss in validation['issues']:
                print(f'     • {iss}')
        _divider('─')
        print(f'  Label      :  {label}')
        print(f'  Confidence :  {prob:.3f}')
        _divider('═')

    return features, validation, label, prob, s5


if __name__ == '__main__':
    features, validation, label, prob, s5 = run_pipeline(
        window_id=0,
        plot=True,
        plot_dir='plots',
    )

    with open('output_features.json', 'w') as f:
        json.dump(features, f, indent=2, cls=NaNEncoder)

    print('\n  Features saved → output_features.json')