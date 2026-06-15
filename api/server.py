# api/server.py
# Phase E — FastAPI endpoint
# Run with: uvicorn api.server:app --reload --port 8000

import os
import sys
import json
import time
import logging
import datetime

import asyncio
from fastapi.responses import StreamingResponse
from collections import deque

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
BASE_DIR     = os.path.dirname(os.path.dirname(__file__))
STATIC_DIR   = os.path.join(os.path.dirname(__file__), 'static')
LOGS_DIR     = os.path.join(BASE_DIR, 'logs')
HISTORY_FILE = os.path.join(LOGS_DIR, 'session_history.json')
LOG_FILE     = os.path.join(LOGS_DIR,
    f'pipeline_{datetime.datetime.now().strftime("%Y%m%d")}.log')

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(LOGS_DIR,   exist_ok=True)

# ── Logger ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level    = logging.INFO,
    format   = '%(asctime)s  %(levelname)s  %(message)s',
    handlers = [
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger('stress_pipeline')


# ── Live signal buffer ────────────────────────────────────────────────────────
# Holds the last 30 seconds of signal data pushed from run_live.py
# deque with maxlen so it auto-drops old data
_signal_buffer = deque(maxlen=30)   # 30 entries × 1 per second = 30s window
_signal_lock   = asyncio.Lock()
_sse_clients   = set()              # active SSE connections
# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = 'EmotiBit Stress Detection API',
    description = 'Real-time driver stress monitoring with LLM-powered advice',
    version     = '1.0.0',
)
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')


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
    context        : dict
    session_label  : Optional[str] = 'live'
    emotibit_live  : Optional[bool] = False   # set by run_live.py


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
    emotibit_live  : bool
    raw_features   : dict


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get('/', response_class=HTMLResponse)
async def dashboard():
    html_path = os.path.join(STATIC_DIR, 'index.html')
    if not os.path.exists(html_path):
        return HTMLResponse('<h1>Dashboard not found</h1>', status_code=404)
    with open(html_path, encoding='utf-8') as f:
        return HTMLResponse(f.read())


@app.post('/analyse', response_model=AnalyseResponse)
async def analyse(request: AnalyseRequest):
    """
    Main endpoint — takes context JSON from run_live.py,
    runs LangGraph agent, returns stress result + LLM advice.

    emotibit_live is set by run_live.py:
        True  → fresh data captured from device this session
        False → pipeline ran on stale/saved CSV data
    """
    t_start = time.time()
    logger.info(
        f'Analyse request — session: {request.session_label}  '
        f'emotibit_live: {request.emotibit_live}'
    )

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
            'result'        : result.get('result',         'unknown'),
            'confidence'    : float(result.get('confidence',    0)),
            'advice'        : result.get('advice',         ''),
            'watch_for'     : result.get('watch_for',      ''),
            'judge_score'   : float(result.get('judge_score',   0)),
            'sources'       : result.get('sources',        []),
            'signal_quality': result.get('signal_quality', 'unknown'),
            'warnings'      : result.get('warnings',       []),
            'retries'       : int(result.get('retries',    0)),
            'latency_ms'    : latency_ms,
            'timestamp'     : timestamp,
            'emotibit_live' : request.emotibit_live,   # pass through from caller,
            'raw_features'  : request.context.get('raw_features', {})
        }

        logger.info(
            f'Result: {response_data["result"]}  '
            f'conf={response_data["confidence"]:.2f}  '
            f'latency={latency_ms}ms  '
            f'emotibit_live={response_data["emotibit_live"]}'
        )

        # Persist to history
        history = load_history()
        history.append(response_data)
        if len(history) > 50:
            history = history[-50:]
        print(f'  [DEBUG] raw_features keys: {list(response_data.get("raw_features", {}).keys())}')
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
    logger.info('History cleared')
    return JSONResponse(content={'status': 'cleared'})


@app.get('/logs')
async def get_logs(lines: int = 20):
    """Return last N lines of today's pipeline log."""
    if not os.path.exists(LOG_FILE):
        return JSONResponse(content={'lines': []})
    with open(LOG_FILE, encoding='utf-8') as f:
        all_lines = f.readlines()
    last = [l.rstrip() for l in all_lines[-lines:]]
    return JSONResponse(content={'lines': last, 'log_file': LOG_FILE})


@app.get('/health')
async def health():
    history = load_history()
    last    = history[-1] if history else {}
    return {
        'status'          : 'ok',
        'sessions_on_disk': len(history),
        'emotibit_live'   : last.get('emotibit_live', False),
        'log_file'        : LOG_FILE,
    }
    
@app.post('/signal')
async def receive_signal(data: dict):
    """
    Called by run_live.py every second during capture.
    Stores chunk and broadcasts to all SSE clients.
    """
    chunk = {
        'ppg_green'  : data.get('ppg_green',   []),
        'eda'        : data.get('eda',          []),
        'temp'       : data.get('temp',         []),
        'elapsed_sec': data.get('elapsed_sec',  0),
        'ts'         : datetime.datetime.now().isoformat(),
    }

    async with _signal_lock:
        _signal_buffer.append(chunk)

    # Broadcast to all connected SSE clients
    msg = f'data: {json.dumps(chunk)}\n\n'
    dead = set()
    for q in list(_sse_clients):
        try:
            await q.put(msg)
        except Exception:
            dead.add(q)
    _sse_clients.difference_update(dead)

    return JSONResponse(content={'status': 'ok'})


@app.get('/stream')
async def stream_signals():
    """
    SSE endpoint — browser connects once, receives signal chunks as they arrive.
    Each event is a JSON object with ppg_green, eda, temp arrays.
    """
    queue = asyncio.Queue()
    _sse_clients.add(queue)

    # Send buffered history immediately on connect
    # so the chart fills in rather than starting empty
    async with _signal_lock:
        history = list(_signal_buffer)

    async def event_generator():
        # Send history first
        for chunk in history:
            yield f'data: {json.dumps(chunk)}\n\n'

        # Then stream live
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=30)
                    yield msg
                except asyncio.TimeoutError:
                    yield ': keepalive\n\n'   # prevent browser timeout
        finally:
            _sse_clients.discard(queue)

    return StreamingResponse(
        event_generator(),
        media_type='text/event-stream',
        headers={
            'Cache-Control'              : 'no-cache',
            'X-Accel-Buffering'          : 'no',
            'Access-Control-Allow-Origin': '*',
        }
    )


if __name__ == '__main__':
    uvicorn.run('api.server:app', host='0.0.0.0', port=8000, reload=True)