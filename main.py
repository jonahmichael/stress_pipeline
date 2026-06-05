# main.py

import json
import numpy as np
from pipeline.stage1_quality import run_stage1
from pipeline.stage2_filtering import run_stage2
from pipeline.stage3_artifacts import run_stage3
from pipeline.stage4_decomposition import run_stage4
from pipeline.stage5_segmentation import run_stage5


class NaNEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def run_pipeline(verbose=True):
    s1 = run_stage1()
    s2 = run_stage2(s1)
    s3 = run_stage3(s2)
    s4 = run_stage4(s3)
    s5 = run_stage5(s4)

    features = s5['features_raw']
    validation = s5['validation']

    if verbose:
        print('\n' + '='*55)
        print('PIPELINE COMPLETE')
        print('='*55)
        print(f"  Overall OK       : {validation['overall_ok']}")
        print(f"  Issues           : {validation['issues'] or 'None'}")
        print(f"  Features ready   : {s5['n_features']}")
        print(f"  NaN count        : {s5['n_nan']}")
        print('='*55)

    return features, validation


if __name__ == '__main__':
    features, validation = run_pipeline()

    # save features to JSON for inspection
    with open('output_features.json', 'w') as f:
        json.dump(features, f, indent=2, cls=NaNEncoder)
    print('\nFeatures saved to output_features.json')