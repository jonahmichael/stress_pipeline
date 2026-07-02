# live/run_live.py
# Phase 1 : 60s baseline  → Stage 0→3  → save baseline
# Phase 2+: continuous 60s windows → Stage 0→4 → POST to dashboard
#           Runs until Ctrl+C

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import json
import datetime
import traceback
import numpy as np
import requests

from live.emotibit_capture  import detect_emotibit, capture_session
from models.threshold_stress import load_baseline
from pipeline.stage5_lda_classify import run_stage5   # add this import at the top

BASE_PATH        = r'D:\Emotibit-Data\live_sessions'
BASELINE_SECONDS = 60
WINDOW_SECONDS   = 60      # each stress window
API_URL          = 'http://localhost:8000/analyse'
import threading

# ── Signal streaming to dashboard ─────────────────────────────────────────────

SIGNAL_URL = 'http://localhost:8000/signal'
_signal_push_enabled = False

def _push_signal_chunk(ppg_green, eda_vals, temp_vals, elapsed_sec):
    """
    Called by emotibit_capture every second during recording.
    Fires-and-forgets to /signal endpoint — never blocks capture.
    """
    if not _signal_push_enabled:
        return
    def _send():
        try:
            requests.post(SIGNAL_URL, json={
                'ppg_green'  : ppg_green,
                'eda'        : eda_vals,
                'temp'       : temp_vals,
                'elapsed_sec': elapsed_sec,
            }, timeout=2)
        except Exception:
            pass
    threading.Thread(target=_send, daemon=True).start()

# ── Serialisation ─────────────────────────────────────────────────────────────

def _s(v):
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if isinstance(v, np.integer):  return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.ndarray):  return v.tolist()
    if isinstance(v, bool):        return bool(v)
    return v


# ── Session logger ────────────────────────────────────────────────────────────

class SessionLogger:
    def __init__(self, session_path):
        self.session_path = session_path
        self.lines        = []
        self.started_at   = datetime.datetime.now().isoformat()

    def log(self, msg=''):
        print(msg)
        self.lines.append(str(msg))

    def save(self, result_dict, phase):
        ts      = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        payload = {
            'session_code': ts,
            'phase'       : phase,
            'started_at'  : self.started_at,
            'completed_at': datetime.datetime.now().isoformat(),
            'session_path': self.session_path,
            'result'      : result_dict,
            'terminal_log': self.lines,
        }
        log_dir  = os.path.join(BASE_PATH, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f'session_{phase}_{ts}.json')
        with open(log_path, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f'\n  [LOG]  saved → {log_path}')
        return log_path


# ── Config override ───────────────────────────────────────────────────────────

def _set_config(folder):
    """Point config.py at the CSVs in folder. No module reload needed."""
    import config
    config.EDA_FILE = os.path.join(folder, 'eda_temp_emotibit.csv')
    config.PPG_FILE = os.path.join(folder, 'ppg_emotibit.csv')
    config.IMU_FILE = os.path.join(folder, 'acc_n_gyro.csv')


# ── Run pipeline on a folder ──────────────────────────────────────────────────

def _run_pipeline_stages(folder):
    """
    Stage 0→2B on CSVs in folder.
    Modules are reloaded each call so config path changes take effect.
    """
    _set_config(folder)

    import importlib
    import pipeline.stage0_alignment as _s0
    import pipeline.stage1_motion    as _s1
    import pipeline.stage2a_ppg      as _s2a
    import pipeline.stage2b_eda      as _s2b

    importlib.reload(_s0)
    importlib.reload(_s1)
    importlib.reload(_s2a)
    importlib.reload(_s2b)

    s0  = _s0.run_stage0()
    push_signal_to_dashboard(s0)
    s1  = _s1.run_stage1(s0)
    s2a = _s2a.run_stage2a(s1)
    s2b = _s2b.run_stage2b(s2a)
    return s2b


# ── Post to dashboard ─────────────────────────────────────────────────────────

def _post_to_dashboard(context, session_label, emotibit_live):
    try:
        resp = requests.post(
            API_URL,
            json    = {
                'context'      : context,
                'session_label': session_label,
                'emotibit_live': emotibit_live,
            },
            timeout = 120,
        )
        resp.raise_for_status()
        data = resp.json()
        print(f'  [API]  Result: {data.get("result")}  '
              f'conf={data.get("confidence")}  '
              f'judge={data.get("judge_score")}  '
              f'latency={data.get("latency_ms")}ms')
        print(f'  [API]  Advice    : {data.get("advice")}')
        print(f'  [API]  Watch for : {data.get("watch_for")}')
        return data
    except requests.exceptions.ConnectionError:
        print(f'  [API]  ⚠ Server not running — result saved locally only')
        print(f'         Start: uvicorn api.server:app --port 8000')
        return None
    except Exception as e:
        print(f'  [API]  ⚠ Error: {e}')
        return None


# ── Phase 1: Baseline ─────────────────────────────────────────────────────────

def run_baseline_phase(board, session_path, logger):
    baseline_folder = os.path.join(session_path, 'baseline')
    os.makedirs(baseline_folder, exist_ok=True)

    logger.log('\n' + '='*60)
    logger.log('  PHASE 1 — BASELINE  (60s)')
    logger.log('  Sit still · relax · breathe normally')
    logger.log('='*60)

    input('\n  Press Enter when ready...')
    
    # Hook signal callback into capture module
    import live.emotibit_capture as _cap
    _cap.on_signal_chunk = _push_signal_chunk

    captured = capture_session(
        board, baseline_folder,
        duration_seconds=BASELINE_SECONDS,
        label='baseline'
    )
    if captured is None:
        logger.log('  ⚠ Capture failed.')
        return None

    s2b = _run_pipeline_stages(baseline_folder)

    from pipeline.plot_morphology import plot_morphology
    plot_morphology(s2b, save_dir=session_path, label='baseline')

    from pipeline.stage3_baseline import run_stage3
    s3       = run_stage3(s2b)
    baseline = s3['baseline']

    logger.log('\n  [BASELINE]')
    logger.log(f'    hr_mean  : {baseline.get("hr_baseline")}')
    logger.log(f'    rmssd    : {baseline.get("rmssd_baseline")}')
    logger.log(f'    scl_mean : {baseline.get("scl_baseline")}')

    logger.save({
        'phase'   : 'baseline',
        'baseline': {k: _s(v) for k, v in baseline.items()},
        'hrv'     : {k: _s(v) for k, v in s3['hrv_features'].items()},
        'eda'     : {k: _s(v) for k, v in s3['eda_features'].items()},
    }, phase='baseline')

    return s3


# ── Process one stress window ─────────────────────────────────────────────────

def _process_window(board, session_path, window_num, logger):
    """
    Capture one 60s window, run pipeline, classify, post to dashboard.
    Returns True if successful, False if capture failed.
    """
    window_folder = os.path.join(
        session_path, f'window_{window_num:03d}'
    )
    os.makedirs(window_folder, exist_ok=True)

    logger.log(f'\n{"─"*60}')
    logger.log(f'  WINDOW {window_num}  —  {WINDOW_SECONDS}s recording')
    logger.log(f'{"─"*60}')
    
    # Hook signal callback into capture module
    import live.emotibit_capture as _cap
    _cap.on_signal_chunk = _push_signal_chunk
    
    import time
    print('  Starting in 5 seconds — stay still...')
    for i in range(5, 0, -1):
        print(f'  {i}...', end='\r')
        time.sleep(1)

    # ── Capture ───────────────────────────────────────────────────
    captured = capture_session(
        board, window_folder,
        duration_seconds=WINDOW_SECONDS,
        label='stress'
    )
    if captured is None:
        logger.log(f'  ⚠ Window {window_num} capture failed — skipping')
        return False

    # ── Pipeline ──────────────────────────────────────────────────
    try:
        s2b = _run_pipeline_stages(window_folder)
    except Exception as e:
        logger.log(f'  ⚠ Pipeline error: {e}')
        traceback.print_exc()
        return False

    # ── Plot ──────────────────────────────────────────────────────
    from pipeline.plot_morphology import plot_morphology
    plot_morphology(
        s2b,
        save_dir=window_folder,
        label=f'window_{window_num:03d}'
    )

    # ── Classify ──────────────────────────────────────────────────
    baseline = load_baseline()
    if baseline is None:
        logger.log('  ⚠ No baseline — skipping classification')
        return False

    s2b['baseline'] = baseline
    s3 = {**s2b, 'baseline': baseline}

    from pipeline.stage4_classify import run_stage4
    s4 = run_stage4(s3)
    s5 = run_stage5(s4)   # add this line


    # ── Context + POST ────────────────────────────────────────────
    from agent.context_builder import build_context
    session_label = (
        f'window_{window_num:03d}_'
        f'{datetime.datetime.now().strftime("%H%M%S")}'
    )
    context = build_context(
        s4,
        baseline=baseline,
        session_label=session_label
    )

    api_result = _post_to_dashboard(
        context,
        session_label=session_label,
        emotibit_live=True
    )

    # ── Terminal summary ──────────────────────────────────────────
    label   = s4['label']
    prob    = s4['confidence']
    verdict = 'STRESS' if label == 1 else 'CALM'
    bar     = '█' * int(prob * 20)
    empty   = '░' * (20 - int(prob * 20))

    logger.log(f'\n  Window {window_num} result:')
    logger.log(f'  {verdict}  [{bar}{empty}]  {prob:.2f}')
    logger.log(f'  {"─"*50}')
    for feat, v_str in s4['detail'].items():
        logger.log(f'  {feat:<18} : {v_str}')
    logger.log(f'  {"─"*50}')

    # ── Save window log ───────────────────────────────────────────
    log_data = {
        'window'        : window_num,
        'label'         : int(s4['label']),
        'verdict'       : verdict,
        'confidence'    : round(float(s4['confidence']), 4),
        'features'      : {k: _s(v) for k, v in s4['features'].items()},
        'per_feature'   : {k: str(v) for k, v in s4['detail'].items()},
        'emotibit_live' : True,
        'api_advice'    : api_result.get('advice') if api_result else None,
    }
    log_path = os.path.join(
        window_folder,
        f'result_window_{window_num:03d}.json'
    )
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)

    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def run_live():
    print('\n' + '█'*60)
    print('█' + '  EmotiBit Live Stress Detection'.center(58) + '█')
    print('█' + '  60s baseline  then  continuous 60s windows'.center(58) + '█')
    print('█'*60)
    print(f'\n  Save path  : {BASE_PATH}')
    print(f'  Dashboard  : {API_URL}')
    print(f'  Press Ctrl+C to stop at any time\n')

    # ── Check dashboard ───────────────────────────────────────────
    # try:
    #     r = requests.get('http://localhost:8000/health', timeout=3)
    #     if r.status_code == 200:
    #         print('  [API]  ✓ Dashboard server detected')
    # except Exception:
    #     print('  [API]  ⚠ Dashboard not running — results saved locally only')
    #     print('         Start: uvicorn api.server:app --port 8000\n')
    
    # Enable signal streaming only if dashboard is reachable
    global _signal_push_enabled
    try:
        r = requests.get('http://localhost:8000/health', timeout=3)
        if r.status_code == 200:
            _signal_push_enabled = True
            print('  [STREAM] Live signal streaming enabled')
    except Exception:
        _signal_push_enabled = False

    # ── Session folder ────────────────────────────────────────────
    ts           = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    session_path = os.path.join(BASE_PATH, f'session_{ts}')
    os.makedirs(session_path, exist_ok=True)

    logger = SessionLogger(session_path)
    board  = detect_emotibit(timeout_sec=30)

    try:
        # ── Phase 1: Baseline ─────────────────────────────────────
        s3 = run_baseline_phase(board, session_path, logger)
        if s3 is None:
            print('  ⚠ Baseline failed — aborting.')
            return

        # ── Continuous windows until Ctrl+C ───────────────────────
        print('\n' + '='*60)
        print('  CONTINUOUS MONITORING — press Ctrl+C to stop')
        print('='*60)

        window_num = 1
        while True:
            success = _process_window(
                board, session_path, window_num, logger
            )
            if not success:
                logger.log(f'  Window {window_num} failed — continuing to next')
            window_num += 1
            # no sleep — next capture starts immediately after POST returns

    except KeyboardInterrupt:
        print('\n\n' + '='*60)
        print(f'  Session stopped by user after {window_num - 1} window(s).')
        print('='*60)

    except Exception as e:
        print(f'\n  ⚠ Unexpected error: {e}')
        traceback.print_exc()

    finally:
        try:
            board.release_session()
            print('\n  EmotiBit session released.')
        except Exception:
            pass

        print(f'\n  Session data saved → {session_path}')

def push_signal_to_dashboard(stage0_out, n_points=75):
    """
    Push latest raw signal chunk to FastAPI /signal endpoint.
    Called every window so dashboard charts update.
    """
    try:
        ppg   = stage0_out.get('ppg_green', [])
        eda   = stage0_out.get('eda', [])
        temp  = stage0_out.get('temp_1', [])

        payload = {
            'ppg_green': ppg[-n_points:].tolist() if hasattr(ppg, 'tolist') else list(ppg[-n_points:]),
            'eda'      : eda[-n_points:].tolist() if hasattr(eda, 'tolist') else list(eda[-n_points:]),
            'temp'     : temp[-n_points:].tolist() if hasattr(temp, 'tolist') else list(temp[-n_points:]),
        }
        requests.post(
            'http://localhost:8000/signal',
            json=payload,
            timeout=3,
        )
    except Exception:
        pass  # silently ignore if server not running
if __name__ == '__main__':
    run_live()