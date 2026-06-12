# live/run_live.py
# Phase 1: record 60s baseline → Stage 0→3
# Phase 2: record 120s stress  → Stage 0→4 → POST to FastAPI → dashboard updates

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import json
import datetime
import traceback
import numpy as np
import requests

from live.emotibit_capture import detect_emotibit, capture_session
from models.threshold_stress import load_baseline

BASE_PATH        = r'D:\Emotibit-Data\live_sessions'
BASELINE_SECONDS = 60
STRESS_SECONDS   = 120
API_URL          = 'http://localhost:8000/analyse'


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
            'session_code' : session_code,
            'phase'        : phase,
            'started_at'   : self.started_at,
            'completed_at' : datetime.datetime.now().isoformat(),
            'session_path' : self.session_path,
            'result'       : result_dict,
            'terminal_log' : self.lines,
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


# ── Post to FastAPI dashboard ─────────────────────────────────────────────────

def post_to_dashboard(context, session_label):
    """
    POST context JSON to FastAPI /analyse endpoint.
    FastAPI runs the LangGraph agent and saves result to history.
    Dashboard picks it up on next poll.
    """
    print(f'\n  [DASHBOARD] POSTing to {API_URL}...')
    try:
        payload = {
            'context'      : context,
            'session_label': session_label,
        }
        response = requests.post(
            API_URL,
            json    = payload,
            timeout = 60,    # agent call can take up to 10s
        )
        if response.status_code == 200:
            data = response.json()
            print(f'  [DASHBOARD] ✓ Result posted successfully')
            print(f'  [DASHBOARD] Result     : {data.get("result")}')
            print(f'  [DASHBOARD] Confidence : {data.get("confidence")}')
            print(f'  [DASHBOARD] Advice     : {data.get("advice")}')
            print(f'  [DASHBOARD] Latency    : {data.get("latency_ms")} ms')
            return data
        else:
            print(f'  [DASHBOARD] ⚠ POST failed: {response.status_code} {response.text}')
            return None
    except requests.exceptions.ConnectionError:
        print(f'  [DASHBOARD] ⚠ FastAPI server not running at {API_URL}')
        print(f'             Start with: uvicorn api.server:app --port 8000')
        return None
    except Exception as e:
        print(f'  [DASHBOARD] ⚠ Error: {e}')
        return None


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

    plot_morphology(s2b, save_dir=session_path, label='baseline')

    s3 = run_stage3(s2b)

    baseline = s3['baseline']
    logger.log('\n  [BASELINE] Personal baseline captured:')
    logger.log(f'             hr_mean  : {baseline.get("hr_baseline")}')
    logger.log(f'             rmssd    : {baseline.get("rmssd_baseline")}')
    logger.log(f'             scl_mean : {baseline.get("scl_baseline")}')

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

    set_config(stress_path)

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

    plot_morphology(s2b, save_dir=session_path, label='stress')

    baseline = load_baseline()
    if baseline is None:
        logger.log('  ⚠ No baseline found.')
        return None

    s2b['baseline'] = baseline
    s3 = {**s2b, 'baseline': baseline}
    s4 = m4.run_stage4(s3)

    # ── Build context (Phase A) ───────────────────────────────────
    from agent.context_builder import build_context
    session_code = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    context = build_context(
        s4,
        baseline=baseline,
        session_label=f'stress_{session_code}'
    )

    # ── POST to FastAPI → LangGraph agent runs → dashboard updates ─
    dashboard_result = post_to_dashboard(
        context,
        session_label=f'stress_{session_code}'
    )

    return s4, context, dashboard_result


# ── Print final result ────────────────────────────────────────────────────────

def print_final(s4, dashboard_result, logger):
    label   = s4['label']
    prob    = s4['confidence']
    verdict = 'STRESS' if label == 1 else 'CALM'
    bar     = '█' * int(prob * 30)
    empty   = '░' * (30 - int(prob * 30))

    logger.log('\n' + '█'*60)
    logger.log('█' + ' '*58 + '█')
    logger.log('█' + f'  RESULT : {verdict}'.center(58) + '█')
    logger.log('█' + f'  [{bar}{empty}]  {prob:.2f}'.center(58) + '█')
    logger.log('█' + ' '*58 + '█')
    logger.log('█'*60)

    if dashboard_result:
        logger.log(f'\n  [DASHBOARD] Advice: {dashboard_result.get("advice")}')
        logger.log(f'  [DASHBOARD] Watch : {dashboard_result.get("watch_for")}')
        logger.log(f'  [DASHBOARD] Judge : {dashboard_result.get("judge_score")} / 10')
        logger.log(f'  [DASHBOARD] Latency: {dashboard_result.get("latency_ms")} ms')
    else:
        logger.log('\n  [DASHBOARD] ⚠ Dashboard not updated — server may not be running')

    logger.log('\n  Per-feature breakdown:')
    logger.log(f'  {"─"*52}')
    for feat, verdict_str in s4['detail'].items():
        logger.log(f'  {feat:<18} : {verdict_str}')
    logger.log(f'  {"─"*52}')


# ── Main ──────────────────────────────────────────────────────────────────────

def run_live():
    print()
    print('█'*60)
    print('█' + '  EmotiBit Live Stress Detection'.center(58) + '█')
    print('█' + '  Phase 1: 60s baseline  →  Phase 2: 120s stress'.center(58) + '█')
    print('█'*60)
    print(f'\n  Save path  : {BASE_PATH}')
    print(f'  Dashboard  : {API_URL}')
    print(f'  Press Ctrl+C to abort at any time\n')

    # ── Check if dashboard is running ─────────────────────────────
    try:
        r = requests.get('http://localhost:8000/health', timeout=3)
        if r.status_code == 200:
            print('  [DASHBOARD] ✓ FastAPI server detected at localhost:8000')
        else:
            print('  [DASHBOARD] ⚠ Server responded but may have issues')
    except Exception:
        print('  [DASHBOARD] ⚠ FastAPI server NOT detected at localhost:8000')
        print('             Results will still be saved locally.')
        print('             To enable dashboard: uvicorn api.server:app --port 8000\n')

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
        stress_result = run_stress_phase(board, session_path, logger)
        if stress_result is None:
            print('  ⚠ Stress phase failed — aborting.')
            return

        s4, context, dashboard_result = stress_result

        # ── Final result ──────────────────────────────────────────
        print_final(s4, dashboard_result, logger)

        # ── Save stress phase log ─────────────────────────────────
        result_dict = {
            'label'              : int(s4['label']),
            'verdict'            : 'STRESS' if s4['label'] == 1 else 'CALM',
            'confidence'         : round(float(s4['confidence']), 4),
            'features'           : {k: _s(v) for k, v in s4['features'].items()},
            'per_feature_verdict': {k: str(v) for k, v in s4['detail'].items()},
            'hrv'                : {k: _s(v) for k, v in s4['hrv_features'].items()},
            'eda'                : {k: _s(v) for k, v in s4['eda_features'].items()},
            'dashboard_result'   : dashboard_result,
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