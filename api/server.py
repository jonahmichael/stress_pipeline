# api/server.py
# Phase E — FastAPI endpoint
# Run with: uvicorn api.server:app --reload --port 8000

import os
import sys
import json
import time
import logging
import datetime
import subprocess

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn

from agent.stress_agent import run_agent

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(__file__))
STATIC_DIR  = os.path.join(os.path.dirname(__file__), 'static')
LOGS_DIR    = os.path.join(BASE_DIR, 'logs')
HISTORY_FILE = os.path.join(LOGS_DIR, 'session_history.json')
LOG_FILE    = os.path.join(LOGS_DIR,
    f'pipeline_{datetime.datetime.now().strftime("%Y%m%d")}.log')

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(LOGS_DIR,   exist_ok=True)

# ── File logger ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = '%(asctime)s  %(levelname)s  %(message)s',
    handlers= [
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger('stress_pipeline')

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = 'EmotiBit Stress Detection API',
    description = 'Real-time driver stress monitoring with LLM-powered advice',
    version     = '1.0.0',
)
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')

# ── EmotiBit connection state ─────────────────────────────────────────────────
emotibit_state = {
    'connected'   : False,
    'last_checked': None,
    'last_error'  : None,
}


# ── History helpers ───────────────────────────────────────────────────────────

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)


# ── Request / Response models ─────────────────────────────────────────────────

class AnalyseRequest(BaseModel):
    context      : dict
    session_label: Optional[str] = 'live'


class AnalyseResponse(BaseModel):
    session_label  : str
    result         : str
    confidence     : float
    advice         : str
    watch_for      : str
    judge_score    : float
    sources        : list
    signal_quality : str
    warnings       : list
    retries        : int
    latency_ms     : float
    timestamp      : str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get('/', response_class=HTMLResponse)
async def dashboard():
    html_path = os.path.join(STATIC_DIR, 'index.html')
    if not os.path.exists(html_path):
        return HTMLResponse('<h1>Dashboard not found</h1>', status_code=404)
    with open(html_path, encoding='utf-8') as f:
        return HTMLResponse(f.read())


@app.get('/status')
async def emotibit_status():
    """
    Actively checks if EmotiBit is reachable via BrainFlow.
    Tries to prepare a session — succeeds if device is on WiFi.
    Times out after 3 seconds to avoid blocking the UI.
    """
    global emotibit_state
    now = datetime.datetime.now().isoformat()

    try:
        from brainflow.board_shim import (
            BoardShim, BrainFlowInputParams,
            BoardIds, BrainFlowError
        )
        BoardShim.disable_board_logger()
        params   = BrainFlowInputParams()
        board_id = BoardIds.EMOTIBIT_BOARD.value
        board    = BoardShim(board_id, params)

        board.prepare_session()
        board.release_session()

        emotibit_state = {
            'connected'   : True,
            'last_checked': now,
            'last_error'  : None,
        }
        logger.info('EmotiBit status check: CONNECTED')

    except Exception as e:
        emotibit_state = {
            'connected'   : False,
            'last_checked': now,
            'last_error'  : str(e),
        }
        logger.info(f'EmotiBit status check: NOT CONNECTED ({e})')

    return JSONResponse(content=emotibit_state)


@app.post('/restart')
async def restart():
    """
    Clears EmotiBit connection state so the next status check
    will attempt a fresh connection. Does NOT clear history.
    """
    global emotibit_state
    emotibit_state = {
        'connected'   : False,
        'last_checked': None,
        'last_error'  : None,
    }
    logger.info('Restart requested — EmotiBit state reset')
    return JSONResponse(content={
        'status' : 'restarted',
        'message': 'EmotiBit state reset. Status will re-check on next poll.'
    })


@app.post('/analyse', response_model=AnalyseResponse)
async def analyse(request: AnalyseRequest):
    """
    Main endpoint — takes context JSON, runs LangGraph agent,
    returns stress result + LLM advice + latency.
    """
    t_start = time.time()
    logger.info(f'Analyse request — session: {request.session_label}')

    try:
        result = run_agent(
            context       = request.context,
            session_label = request.session_label,
        )

        if result is None:
            raise HTTPException(status_code=500,
                                detail='Agent returned no output')

        latency_ms = round((time.time() - t_start) * 1000, 1)
        timestamp  = datetime.datetime.now().isoformat()

        response_data = {
            'session_label' : result.get('session_label', 'unknown'),
            'result'        : result.get('result', 'unknown'),
            'confidence'    : float(result.get('confidence', 0)),
            'advice'        : result.get('advice', ''),
            'watch_for'     : result.get('watch_for', ''),
            'judge_score'   : float(result.get('judge_score', 0)),
            'sources'       : result.get('sources', []),
            'signal_quality': result.get('signal_quality', 'unknown'),
            'warnings'      : result.get('warnings', []),
            'retries'       : int(result.get('retries', 0)),
            'latency_ms'    : latency_ms,
            'timestamp'     : timestamp,
        }

        logger.info(
            f'Result: {response_data["result"]}  '
            f'conf={response_data["confidence"]:.2f}  '
            f'latency={latency_ms}ms'
        )

        # Persist to history file
        history = load_history()
        history.append(response_data)
        if len(history) > 50:
            history = history[-50:]
        save_history(history)

        return AnalyseResponse(**response_data)

    except Exception as e:
        logger.error(f'Analyse error: {e}')
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/history')
async def get_history():
    """Return persisted session history."""
    return JSONResponse(content=load_history())


@app.delete('/history')
async def delete_history():
    """Delete all session history."""
    save_history([])
    logger.info('History cleared by user')
    return JSONResponse(content={'status': 'cleared'})


@app.get('/logs')
async def get_logs(lines: int = 20):
    """Return last N lines of today's pipeline log file."""
    if not os.path.exists(LOG_FILE):
        return JSONResponse(content={'lines': []})
    with open(LOG_FILE, encoding='utf-8') as f:
        all_lines = f.readlines()
    last = [l.rstrip() for l in all_lines[-lines:]]
    return JSONResponse(content={'lines': last, 'log_file': LOG_FILE})


@app.get('/health')
async def health():
    history = load_history()
    return {
        'status'            : 'ok',
        'sessions_on_disk'  : len(history),
        'emotibit_connected': emotibit_state['connected'],
        'log_file'          : LOG_FILE,
    }


if __name__ == '__main__':
    uvicorn.run('api.server:app', host='0.0.0.0', port=8000, reload=True)