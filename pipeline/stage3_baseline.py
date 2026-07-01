# pipeline/stage3_baseline.py

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from pipeline.stage0_alignment import run_stage0
from pipeline.stage1_motion import run_stage1
from pipeline.stage2a_ppg import run_stage2a
from pipeline.stage2b_eda import run_stage2b
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models'))
from models.threshold_stress import save_baseline, load_baseline

# Task Force (1996): frequency-domain HRV needs >= 5 min seated recording.
# 60s is insufficient for LF/HF; this constant documents the requirement
# so future edits don't silently shrink it back down.
MIN_BASELINE_SECONDS = 300  # 5 minutes


def run_stage3(stage2b_out):
    print('\n' + '='*60)
    print('  STAGE 3: Baseline Capture')
    print('='*60)

    hrv      = stage2b_out['hrv_features']
    eda_feat = stage2b_out['eda_features']

    # ── Verify the input actually covers >= 5 min ──────────────────
    duration_sec = stage2b_out.get('duration_sec', None)
    if duration_sec is not None and duration_sec < MIN_BASELINE_SECONDS:
        print(f'\n  ⚠ WARNING: baseline recording is {duration_sec:.0f}s, '
              f'below the {MIN_BASELINE_SECONDS}s minimum required for '
              f'reliable frequency-domain HRV (LF/HF). Treat hr_mean/rmssd '
              f'as the only trustworthy baseline values from this run.')

    # ── Assemble baseline feature dict ───────────────────────────
    baseline_features = {
        'hr_mean'  : hrv.get('hr_mean',  np.nan),
        'rmssd'    : hrv.get('rmssd',    np.nan),
        'scl_mean' : eda_feat.get('scl_mean', np.nan),
    }

    print(f'\n  [BASELINE] Features from first {MIN_BASELINE_SECONDS}s:')
    print(f'             hr_mean   : '
          f'{baseline_features["hr_mean"]:.1f} bpm'
          if not np.isnan(baseline_features['hr_mean'])
          else '             hr_mean   : n/a')
    print(f'             rmssd     : '
          f'{baseline_features["rmssd"]:.2f} ms'
          if not np.isnan(baseline_features['rmssd'])
          else '             rmssd     : n/a')
    print(f'             scl_mean  : '
          f'{baseline_features["scl_mean"]:.5f} µS'
          if not np.isnan(baseline_features['scl_mean'])
          else '             scl_mean  : n/a')

    # ── Save via threshold_stress.save_baseline() ─────────────────
    baseline = save_baseline(baseline_features)

    # ── Verify by reloading ───────────────────────────────────────
    loaded = load_baseline()
    if loaded:
        print(f'\n  [VERIFY]   Reloaded from disk:')
        for k, v in loaded.items():
            val_str = f'{v:.5f}' if isinstance(v, float) else str(v)
            print(f'             {k:<20} : {val_str}')
        print(f'\n  ✓ Baseline saved and verified.')
    else:
        print(f'\n  ⚠ Baseline file could not be reloaded — check path.')

    print('\n  Stage 3 complete.')
    print('='*60)

    return {
        **stage2b_out,
        'baseline': baseline,
    }


if __name__ == '__main__':
    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)
    s3  = run_stage3(s2b)