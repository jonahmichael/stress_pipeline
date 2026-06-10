# live/run_live.py
# Phase 1: record 60s baseline → Stage 0→3
# Phase 2: record 120s stress  → Stage 0→4 with saved baseline
# Both saved to same session folder, separate CSV subfolders

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import json
import datetime
import traceback
import numpy as np

from live.emotibit_capture import detect_emotibit, capture_session
from models.threshold_stress import load_baseline

BASE_PATH        = r'D:\Emotibit-Data\live_sessions'
BASELINE_SECONDS = 60
STRESS_SECONDS   = 120


# ── Logging helper ────────────────────────────────────────────────────────────

class SessionLogger:
    def __init__(self, session_path):
        self.session_path = session_path
        self.lines        = []
        self.started_at   = datetime.datetime.now().isoformat()

    def log(self, msg=''):
        print(msg)
        self.lines.append(str(msg))

    def save(self, result_dict, phase):
        session_code = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        payload = {
            'session_code'  : session_code,
            'phase'         : phase,
            'started_at'    : self.started_at,
            'completed_at'  : datetime.datetime.now().isoformat(),
            'session_path'  : self.session_path,
            'result'        : result_dict,
            'terminal_log'  : self.lines,
        }

        log_dir  = os.path.join(BASE_PATH, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(
            log_dir, f'session_{phase}_{session_code}.json'
        )

        with open(log_path, 'w') as f:
            json.dump(payload, f, indent=2)

        print(f'\n  [LOG]  {phase} log saved → {log_path}')
        return log_path


# ── Serialisation ─────────────────────────────────────────────────────────────

def _s(v):
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if isinstance(v, np.integer):  return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.ndarray):  return v.tolist()
    if isinstance(v, bool):        return bool(v)
    return v


# ── Config override ───────────────────────────────────────────────────────────

def set_config(folder):
    import config
    config.EDA_FILE = os.path.join(folder, 'eda_temp_emotibit.csv')
    config.PPG_FILE = os.path.join(folder, 'ppg_emotibit.csv')
    config.IMU_FILE = os.path.join(folder, 'acc_n_gyro.csv')
    return config


# ── Phase 1: Baseline ─────────────────────────────────────────────────────────

def run_baseline_phase(board, session_path, logger):
    baseline_path = os.path.join(session_path, 'baseline')
    os.makedirs(baseline_path, exist_ok=True)

    logger.log('\n' + '='*60)
    logger.log('  PHASE 1 — BASELINE CAPTURE')
    logger.log('  Sit still, relax, breathe normally')
    logger.log(f'  Duration: {BASELINE_SECONDS}s')
    logger.log('='*60)

    input('\n  Press Enter when ready to start baseline recording...')

    result = capture_session(
        board, baseline_path,
        duration_seconds=BASELINE_SECONDS,
        label='baseline'
    )

    if result is None:
        logger.log('  ⚠ Baseline capture failed.')
        return None

    logger.log(f'  ✓ Baseline saved → {baseline_path}')

    # ── Run Stage 0→3 ─────────────────────────────────────────────
    set_config(baseline_path)

    from pipeline.stage0_alignment import run_stage0
    from pipeline.stage1_motion    import run_stage1
    from pipeline.stage2a_ppg      import run_stage2a
    from pipeline.stage2b_eda      import run_stage2b
    from pipeline.stage3_baseline  import run_stage3
    from pipeline.plot_morphology  import plot_morphology

    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)

    # morphology plot for baseline
    plot_morphology(
        s2b,
        save_dir=session_path,
        label='baseline'
    )

    s3 = run_stage3(s2b)

    baseline = s3['baseline']
    logger.log('\n  [BASELINE] Personal baseline captured:')
    logger.log(f'             hr_mean  : {baseline.get("hr_baseline", "n/a")}')
    logger.log(f'             rmssd    : {baseline.get("rmssd_baseline", "n/a")}')
    logger.log(f'             scl_mean : {baseline.get("scl_baseline", "n/a")}')

    # save baseline phase log
    logger.save({
        'phase'   : 'baseline',
        'baseline': {k: _s(v) for k, v in baseline.items()},
        'hrv'     : {k: _s(v) for k, v in s3['hrv_features'].items()},
        'eda'     : {k: _s(v) for k, v in s3['eda_features'].items()},
    }, phase='baseline')

    return s3


# ── Phase 2: Stress ───────────────────────────────────────────────────────────

def run_stress_phase(board, session_path, logger):
    stress_path = os.path.join(session_path, 'stress')
    os.makedirs(stress_path, exist_ok=True)

    logger.log('\n' + '='*60)
    logger.log('  PHASE 2 — STRESS RECORDING')
    logger.log('  Start mental math: 300 - 7 = 293 - 7 = 286 ...')
    logger.log('  Keep going, do not stop')
    logger.log(f'  Duration: {STRESS_SECONDS}s')
    logger.log('='*60)

    input('\n  Press Enter when ready to start stress recording...')

    result = capture_session(
        board, stress_path,
        duration_seconds=STRESS_SECONDS,
        label='stress'
    )

    if result is None:
        logger.log('  ⚠ Stress capture failed.')
        return None

    logger.log(f'  ✓ Stress saved → {stress_path}')

    # ── Run Stage 0→4 with saved baseline ────────────────────────
    set_config(stress_path)

    # reload modules with new config
    import importlib
    import pipeline.stage0_alignment as m0
    import pipeline.stage1_motion    as m1
    import pipeline.stage2a_ppg      as m2a
    import pipeline.stage2b_eda      as m2b
    import pipeline.stage4_classify  as m4
    from pipeline.plot_morphology    import plot_morphology

    importlib.reload(m0)
    importlib.reload(m1)
    importlib.reload(m2a)
    importlib.reload(m2b)
    importlib.reload(m4)

    s0  = m0.run_stage0()
    s1  = m1.run_stage1(s0)
    s2a = m2a.run_stage2a(s1)
    s2b = m2b.run_stage2b(s2a)

    # morphology plot for stress phase
    plot_morphology(
        s2b,
        save_dir=session_path,
        label='stress'
    )

    # load baseline saved in phase 1
    baseline = load_baseline()
    if baseline is None:
        logger.log('  ⚠ No baseline found — run baseline phase first.')
        return None

    # inject baseline and skip Stage 3
    s2b['baseline'] = baseline
    s3 = {**s2b, 'baseline': baseline}

    s4 = m4.run_stage4(s3)

    return s4


# ── Print final result ────────────────────────────────────────────────────────

def print_final(s4, logger):
    label  = s4['label']
    prob   = s4['confidence']
    verdict = 'STRESS' if label == 1 else 'CALM'
    bar    = '█' * int(prob * 30)
    empty  = '░' * (30 - int(prob * 30))

    logger.log('\n' + '█'*60)
    logger.log('█' + ' '*58 + '█')
    logger.log('█' + f'  RESULT : {verdict}'.center(58) + '█')
    logger.log('█' + f'  [{bar}{empty}]  {prob:.2f}'.center(58) + '█')
    logger.log('█' + ' '*58 + '█')
    logger.log('█'*60)

    logger.log('\n  Per-feature breakdown:')
    logger.log(f'  {"─"*52}')
    for feat, verdict_str in s4['detail'].items():
        logger.log(f'  {feat:<18} : {verdict_str}')
    logger.log(f'  {"─"*52}')

    q = {
        'ppg_snr_mean'  : round(float(s4['ppg_snr'].mean()), 2),
        'edaqi_mean'    : round(float(s4['edaqi_scores'].mean()), 1),
        'edaqi_good_pct': round(
            100.0 * s4['edaqi_good'].sum() / len(s4['edaqi_good']), 1
        ),
        'motion_windows': int(s4['motion_mask'].sum()),
        'total_windows' : int(len(s4['motion_mask'])),
    }

    logger.log('\n  Signal quality:')
    logger.log(f'  PPG SNR mean   : {q["ppg_snr_mean"]} dB')
    logger.log(f'  EDAQI mean     : {q["edaqi_mean"]} / 100')
    logger.log(f'  EDAQI good     : {q["edaqi_good_pct"]}%')
    logger.log(f'  Motion windows : {q["motion_windows"]} / {q["total_windows"]}')

    return q


# ── Main ──────────────────────────────────────────────────────────────────────

def run_live():
    print()
    print('█'*60)
    print('█' + '  EmotiBit Live Stress Detection'.center(58) + '█')
    print('█' + '  Phase 1: 60s baseline  →  Phase 2: 120s stress'.center(58) + '█')
    print('█'*60)
    print(f'\n  Save path : {BASE_PATH}')
    print(f'  Press Ctrl+C to abort at any time\n')

    # ── Session folder ────────────────────────────────────────────
    ts           = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    session_path = os.path.join(BASE_PATH, f'session_{ts}')
    os.makedirs(session_path, exist_ok=True)

    logger = SessionLogger(session_path)

    # ── Detect hardware ───────────────────────────────────────────
    board = detect_emotibit(timeout_sec=15)

    try:
        # ── Phase 1: Baseline ─────────────────────────────────────
        s3 = run_baseline_phase(board, session_path, logger)
        if s3 is None:
            print('  ⚠ Baseline phase failed — aborting.')
            return

        # ── Phase 2: Stress ───────────────────────────────────────
        s4 = run_stress_phase(board, session_path, logger)
        if s4 is None:
            print('  ⚠ Stress phase failed — aborting.')
            return

        # ── Final result ──────────────────────────────────────────
        quality = print_final(s4, logger)

        # ── Save stress phase log ─────────────────────────────────
        result_dict = {
            'label'              : int(s4['label']),
            'verdict'            : 'STRESS' if s4['label'] == 1 else 'CALM',
            'confidence'         : round(float(s4['confidence']), 4),
            'features'           : {k: _s(v) for k, v in s4['features'].items()},
            'per_feature_verdict': {k: str(v) for k, v in s4['detail'].items()},
            'hrv'                : {k: _s(v) for k, v in s4['hrv_features'].items()},
            'eda'                : {k: _s(v) for k, v in s4['eda_features'].items()},
            'quality'            : quality,
        }

        logger.save(result_dict, phase='stress')

    except KeyboardInterrupt:
        print('\n\n  Aborted by user.')

    except Exception as e:
        print(f'\n  ⚠ Error: {e}')
        traceback.print_exc()

    finally:
        try:
            board.release_session()
        except Exception:
            pass


if __name__ == '__main__':
    run_live()