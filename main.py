# main.py

import argparse
import sys
import os

sys.path.append(os.path.dirname(__file__))

from pipeline.stage0_alignment import run_stage0
from pipeline.stage1_motion    import run_stage1
from pipeline.stage2a_ppg      import run_stage2a
from pipeline.stage2b_eda      import run_stage2b
from pipeline.stage3_baseline  import run_stage3
from pipeline.stage4_classify  import run_stage4


def parse_args():
    parser = argparse.ArgumentParser(
        description='EmotiBit Stress Detection Pipeline',
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--mode',
        choices=['baseline', 'classify', 'full'],
        default='full',
        help=(
            'baseline : run Stage 0→3, save baseline, exit\n'
            'classify : run Stage 0→4, load existing baseline, classify\n'
            'full     : run Stage 0→4, capture baseline from first 60s then classify'
        )
    )
    parser.add_argument('--ppg', type=str, default=None,
                        help='Override PPG CSV path from config.py')
    parser.add_argument('--eda', type=str, default=None,
                        help='Override EDA CSV path from config.py')
    parser.add_argument('--imu', type=str, default=None,
                        help='Override IMU CSV path from config.py')
    return parser.parse_args()


def override_config(args):
    """Override config.py file paths if CLI args provided."""
    import config
    if args.ppg:
        config.PPG_FILE = args.ppg
        print(f'  [CONFIG] PPG override : {args.ppg}')
    if args.eda:
        config.EDA_FILE = args.eda
        print(f'  [CONFIG] EDA override : {args.eda}')
    if args.imu:
        config.IMU_FILE = args.imu
        print(f'  [CONFIG] IMU override : {args.imu}')


def print_banner(mode):
    print('\n' + '█'*60)
    print('█' + ' '*58 + '█')
    print('█' + '  EmotiBit Stress Detection Pipeline'.center(58) + '█')
    print('█' + f'  Mode: {mode.upper()}'.center(58) + '█')
    print('█' + ' '*58 + '█')
    print('█'*60)


def print_final_summary(mode, s4=None, s3=None):
    print('\n' + '='*60)
    print('  PIPELINE COMPLETE')
    print('='*60)

    if mode == 'baseline':
        b = s3['baseline']
        print(f'\n  Baseline saved successfully:')
        print(f'    hr_mean   : {b.get("hr_baseline",  "n/a")}')
        print(f'    rmssd     : {b.get("rmssd_baseline","n/a")}')
        print(f'    scl_mean  : {b.get("scl_baseline",  "n/a")}')
        print(f'\n  Run with --mode classify to classify a new session.')

    elif mode in ('classify', 'full'):
        label  = s4['label']
        prob   = s4['confidence']
        result = '🔴  STRESS DETECTED' if label == 1 else '🟢  CALM'

        print(f'\n  {"─"*50}')
        print(f'  Result      : {result}')
        print(f'  Confidence  : {prob:.2f}')
        print(f'  {"─"*50}')
        print(f'\n  Per-feature breakdown:')
        for feat, verdict in s4['detail'].items():
            print(f'    {feat:<18} : {verdict}')
        print(f'  {"─"*50}')

    print('\n' + '='*60 + '\n')


def main():
    args = parse_args()
    print_banner(args.mode)

    # ── Apply CLI path overrides ──────────────────────────────────
    if any([args.ppg, args.eda, args.imu]):
        print()
        override_config(args)

    # ── Stage 0 & 1 always run ───────────────────────────────────
    s0 = run_stage0()
    s1 = run_stage1(s0)

    # ── Mode: baseline ────────────────────────────────────────────
    if args.mode == 'baseline':
        s2a = run_stage2a(s1)
        s2b = run_stage2b(s2a)
        s3  = run_stage3(s2b)
        print_final_summary('baseline', s3=s3)
        return

    # ── Mode: classify ────────────────────────────────────────────
    if args.mode == 'classify':
        from models.threshold_stress import load_baseline
        baseline = load_baseline()
        if baseline is None:
            print('\n  ⚠ No baseline found at models/baseline_stats.json')
            print('  Run with --mode baseline first to capture a resting baseline.')
            sys.exit(1)
        s2a = run_stage2a(s1)
        s2b = run_stage2b(s2a)
        # inject loaded baseline so Stage 4 uses it
        s2b['baseline'] = baseline
        # skip Stage 3 — baseline already loaded
        s3 = {**s2b, 'baseline': baseline}
        s4 = run_stage4(s3)
        print_final_summary('classify', s4=s4)
        return

    # ── Mode: full ────────────────────────────────────────────────
    if args.mode == 'full':
        s2a = run_stage2a(s1)
        s2b = run_stage2b(s2a)
        s3  = run_stage3(s2b)
        s4  = run_stage4(s3)
        print_final_summary('full', s4=s4)
        return


if __name__ == '__main__':
    main()