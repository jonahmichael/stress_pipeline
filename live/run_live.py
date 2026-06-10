# live/run_live.py
# Record 3 minutes → save CSVs → run new pipeline → save full log as JSON

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import json
import datetime
import traceback
import numpy as np

from live.emotibit_capture import detect_emotibit, capture_session
from models.threshold_stress import load_baseline

BASE_PATH      = r'D:\Emotibit-Data\live_sessions'
RECORD_SECONDS = 180   # 3 minutes


# ── Logging helper ────────────────────────────────────────────────────────────

class SessionLogger:
    """
    Captures everything printed to terminal AND stores structured data.
    Call .log(msg) instead of print() inside the pipeline wrapper.
    Saves full JSON at the end.
    """
    def __init__(self, save_path):
        self.save_path  = save_path
        self.lines      = []         # raw terminal lines
        self.started_at = datetime.datetime.now().isoformat()

    def log(self, msg=''):
        print(msg)
        self.lines.append(msg)

    def save(self, result_dict):
        session_code = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        payload = {
            'session_code'  : session_code,
            'started_at'    : self.started_at,
            'completed_at'  : datetime.datetime.now().isoformat(),
            'record_seconds': RECORD_SECONDS,
            'data_path'     : self.save_path,
            'result'        : result_dict,
            'terminal_log'  : self.lines,
        }

        log_dir  = os.path.join(BASE_PATH, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f'session_{session_code}.json')

        with open(log_path, 'w') as f:
            json.dump(payload, f, indent=2)

        print(f'\n  [LOG]  Session log saved → {log_path}')
        return log_path


# ── Serialisation helper ──────────────────────────────────────────────────────

def _serialise(v):
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if isinstance(v, np.integer):  return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.ndarray):  return v.tolist()
    if isinstance(v, bool):        return bool(v)
    return v


# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_pipeline(session_path, logger):
    """
    Override config paths then run Stage 0 → 4.
    Returns result dict for JSON log.
    """
    import config
    config.EDA_FILE = os.path.join(session_path, 'eda_temp_emotibit.csv')
    config.PPG_FILE = os.path.join(session_path, 'ppg_emotibit.csv')
    config.IMU_FILE = os.path.join(session_path, 'acc_n_gyro.csv')

    logger.log('\n' + '='*60)
    logger.log('  PIPELINE: Starting on captured session')
    logger.log(f'  EDA : {config.EDA_FILE}')
    logger.log(f'  PPG : {config.PPG_FILE}')
    logger.log(f'  IMU : {config.IMU_FILE}')
    logger.log('='*60)

    from pipeline.stage0_alignment import run_stage0
    from pipeline.stage1_motion    import run_stage1
    from pipeline.stage2a_ppg      import run_stage2a
    from pipeline.stage2b_eda      import run_stage2b
    from pipeline.stage3_baseline  import run_stage3
    from pipeline.stage4_classify  import run_stage4

    s0  = run_stage0()
    s1  = run_stage1(s0)
    s2a = run_stage2a(s1)
    s2b = run_stage2b(s2a)
    s3  = run_stage3(s2b)
    s4  = run_stage4(s3)

    # ── Build result dict ─────────────────────────────────────────
    hrv      = s4['hrv_features']
    eda_feat = s4['eda_features']
    baseline = s4.get('baseline', {})

    result = {
        'label'      : int(s4['label']),
        'verdict'    : 'STRESS' if s4['label'] == 1 else 'CALM',
        'confidence' : round(float(s4['confidence']), 4),
        'features'   : {k: _serialise(v) for k, v in s4['features'].items()},
        'baseline'   : {k: _serialise(v) for k, v in baseline.items()},
        'per_feature_verdict': {
            k: str(v) for k, v in s4['detail'].items()
        },
        'hrv': {
            'hr_mean'    : _serialise(hrv.get('hr_mean')),
            'rmssd'      : _serialise(hrv.get('rmssd')),
            'pnn50'      : _serialise(hrv.get('pnn50')),
            'lf_hf_ratio': _serialise(hrv.get('lf_hf_ratio')),
        },
        'eda': {
            'scl_mean'    : _serialise(eda_feat.get('scl_mean')),
            'scl_slope'   : _serialise(eda_feat.get('scl_slope')),
            'scr_count'   : _serialise(eda_feat.get('scr_count')),
            'scr_amp_mean': _serialise(eda_feat.get('scr_amp_mean')),
            'scr_amp_max' : _serialise(eda_feat.get('scr_amp_max')),
        },
        'motion': {
            'motion_windows'    : int(s4['motion_mask'].sum()),
            'total_windows'     : int(len(s4['motion_mask'])),
            'motion_pct'        : round(
                100.0 * s4['motion_mask'].sum() / len(s4['motion_mask']), 1
            ),
        },
        'quality': {
            'ppg_snr_mean'   : round(float(s4['ppg_snr'].mean()), 2),
            'edaqi_mean'     : round(float(s4['edaqi_scores'].mean()), 1),
            'edaqi_good_pct' : round(
                100.0 * s4['edaqi_good'].sum() / len(s4['edaqi_good']), 1
            ),
        },
    }

    return result, s4


# ── Print final result ────────────────────────────────────────────────────────

def print_final(result, logger):
    verdict = result['verdict']
    prob    = result['confidence']
    bar     = '█' * int(prob * 30)
    empty   = '░' * (30 - int(prob * 30))

    logger.log('\n' + '█'*60)
    logger.log('█' + ' '*58 + '█')
    logger.log('█' + f'  RESULT : {verdict}'.center(58) + '█')
    logger.log('█' + f'  Confidence : [{bar}{empty}]  {prob:.2f}'.center(58) + '█')
    logger.log('█' + ' '*58 + '█')
    logger.log('█'*60)

    logger.log('\n  Per-feature breakdown:')
    logger.log(f'  {"─"*50}')
    for feat, verdict_str in result['per_feature_verdict'].items():
        logger.log(f'  {feat:<18} : {verdict_str}')
    logger.log(f'  {"─"*50}')

    logger.log('\n  Signal quality:')
    q = result['quality']
    m = result['motion']
    logger.log(f'  PPG SNR mean   : {q["ppg_snr_mean"]} dB')
    logger.log(f'  EDAQI mean     : {q["edaqi_mean"]} / 100')
    logger.log(f'  EDAQI good     : {q["edaqi_good_pct"]}%')
    logger.log(f'  Motion windows : {m["motion_windows"]} / '
               f'{m["total_windows"]}  ({m["motion_pct"]}%)')


# ── Main entry ────────────────────────────────────────────────────────────────

def run_live():
    print()
    print('█'*60)
    print('█' + '  EmotiBit Live Stress Detection'.center(58) + '█')
    print('█' + f'  Recording {RECORD_SECONDS}s → pipeline → classify'.center(58) + '█')
    print('█'*60)
    print(f'\n  Save path : {BASE_PATH}')
    print(f'  Duration  : {RECORD_SECONDS}s  ({RECORD_SECONDS//60}min)')
    print(f'  Press Ctrl+C to abort\n')

    # ── Detect hardware ───────────────────────────────────────────
    board = detect_emotibit(timeout_sec=15)

    # ── Session folder ────────────────────────────────────────────
    ts           = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    session_path = os.path.join(BASE_PATH, f'session_{ts}')
    os.makedirs(session_path, exist_ok=True)

    logger = SessionLogger(session_path)

    try:
        # ── Record ────────────────────────────────────────────────
        print(f'\n  [RECORD] Starting {RECORD_SECONDS}s capture...')
        result_path = capture_session(
            board,
            session_path,
            duration_seconds=RECORD_SECONDS,
            label=None,
        )

        try:
            board.release_session()
        except Exception:
            pass

        if result_path is None:
            print('  ⚠ Capture failed — aborting.')
            return

        print(f'  ✓ Capture complete → {session_path}')

        # ── Run pipeline ──────────────────────────────────────────
        print('\n  [PIPELINE] Running...')
        result, s4 = run_pipeline(session_path, logger)

        # ── Print result ──────────────────────────────────────────
        print_final(result, logger)

        # ── Save JSON log ─────────────────────────────────────────
        logger.save(result)

    except KeyboardInterrupt:
        print('\n\n  Aborted by user.')
        try:
            board.release_session()
        except Exception:
            pass

    except Exception as e:
        print(f'\n  ⚠ Error: {e}')
        traceback.print_exc()
        try:
            board.release_session()
        except Exception:
            pass


if __name__ == '__main__':
    run_live()