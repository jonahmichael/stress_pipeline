# live/emotibit_capture.py

import time
import pandas as pd
import datetime
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from brainflow.board_shim import (BoardShim, BrainFlowInputParams,
                                   BoardIds, BrainFlowPresets, BrainFlowError)

DEFAULT_HEADERS = [
    'Unknown_1', 'Accel_X', 'Accel_Y', 'Accel_Z',
    'Gyro_X', 'Gyro_Y', 'Gyro_Z',
    'Mag_X', 'Mag_Y', 'Mag_Z',
    'Timestamp', 'Unknown_2'
]
AUX_HEADERS = [
    'Unknown_1', 'PPG_IR', 'PPG_Red', 'PPG_Green',
    'Timestamp', 'Unknown_2'
]
ANC_HEADERS = [
    'Unknown_1', 'EDA', 'Temp_1', 'Temp_2',
    'Timestamp', 'Unknown_2'
]

# ── Signal push callback ──────────────────────────────────────────────────────
# Set this from run_live.py to receive per-second signal chunks.
# Signature: on_signal_chunk(ppg_green, eda, temp_1, elapsed_sec)
on_signal_chunk = None


def detect_emotibit(timeout_sec=15):
    BoardShim.disable_board_logger()
    params   = BrainFlowInputParams()
    board_id = BoardIds.EMOTIBIT_BOARD.value
    board    = BoardShim(board_id, params)

    print(f'Searching for EmotiBit', end='', flush=True)
    start    = time.time()
    last_dot = start

    while True:
        now     = time.time()
        elapsed = now - start
        if now - last_dot >= 1.0:
            print('.', end='', flush=True)
            last_dot = now
        try:
            board.prepare_session()
            try:
                info = BoardShim.get_device_name(board_id)
            except Exception:
                info = 'EMOTIBIT'
            print(f'\n\nEmotiBit {info} detected ({elapsed:.1f}s)\n')
            return board
        except BrainFlowError:
            if elapsed >= timeout_sec:
                print(f'\n\nUnable to detect EmotiBit after {timeout_sec}s.')
                sys.exit(1)
            time.sleep(0.5)


def save_window(data_default, data_aux, data_anc, save_path):
    os.makedirs(save_path, exist_ok=True)
    pd.DataFrame(
        data_default.T,
        columns=DEFAULT_HEADERS[:data_default.shape[0]]
    ).to_csv(os.path.join(save_path, 'acc_n_gyro.csv'), index=False)
    pd.DataFrame(
        data_aux.T,
        columns=AUX_HEADERS[:data_aux.shape[0]]
    ).to_csv(os.path.join(save_path, 'ppg_emotibit.csv'), index=False)
    pd.DataFrame(
        data_anc.T,
        columns=ANC_HEADERS[:data_anc.shape[0]]
    ).to_csv(os.path.join(save_path, 'eda_temp_emotibit.csv'), index=False)


def capture_session(board, save_path, duration_seconds, label=None):
    """
    Capture one session.
    Every second: peek at buffer via get_current_board_data() (non-destructive)
    and call on_signal_chunk() if set — this drives the live dashboard plot.
    At the end: get_board_data() drains the full buffer and saves CSVs.
    """
    os.makedirs(save_path, exist_ok=True)

    # BrainFlow channel indices for EmotiBit
    # AUX preset:  col 1 = PPG_IR, col 2 = PPG_Red, col 3 = PPG_Green
    # ANC preset:  col 1 = EDA,    col 2 = Temp_1,  col 3 = Temp_2
    PPG_GREEN_CH = 3   # 0-indexed column in AUX data
    EDA_CH       = 1
    TEMP1_CH     = 2
    FS_PPG       = 25
    FS_EDA       = 15

    try:
        board.start_stream()

        t_start   = time.time()
        t_end     = t_start + duration_seconds
        last_tick = t_start
        elapsed   = 0

        while True:
            now     = time.time()
            elapsed = now - t_start

            # ── Countdown display ─────────────────────────────────
            remaining = max(0, duration_seconds - elapsed)
            mins      = int(remaining) // 60
            secs      = int(remaining) % 60
            print(
                f'\r  Recording  {mins:02d}:{secs:02d} remaining   ',
                end='', flush=True
            )

            # ── Per-second signal peek ────────────────────────────
            if now - last_tick >= 1.0:
                last_tick = now

                if on_signal_chunk is not None:
                    try:
                        # peek — does NOT consume buffer
                        n_peek  = FS_PPG * 2   # last 2 seconds of PPG
                        aux_peek = board.get_current_board_data(
                            n_peek,
                            preset=BrainFlowPresets.AUXILIARY_PRESET
                        )
                        anc_peek = board.get_current_board_data(
                            FS_EDA * 2,
                            preset=BrainFlowPresets.ANCILLARY_PRESET
                        )

                        ppg_green = (
                            aux_peek[PPG_GREEN_CH].tolist()
                            if aux_peek.shape[0] > PPG_GREEN_CH
                            else []
                        )
                        eda_vals = (
                            anc_peek[EDA_CH].tolist()
                            if anc_peek.shape[0] > EDA_CH
                            else []
                        )
                        temp_vals = (
                            anc_peek[TEMP1_CH].tolist()
                            if anc_peek.shape[0] > TEMP1_CH
                            else []
                        )

                        on_signal_chunk(
                            ppg_green,
                            eda_vals,
                            temp_vals,
                            round(elapsed, 1)
                        )
                    except Exception:
                        pass   # never let peek errors break the capture

            # ── Done? ─────────────────────────────────────────────
            if now >= t_end:
                break

            time.sleep(0.1)

        print(f'\r  Recording  00:00 — done!          ')

        # ── Drain full buffer ─────────────────────────────────────
        data_default = board.get_board_data(
            preset=BrainFlowPresets.DEFAULT_PRESET)
        data_aux     = board.get_board_data(
            preset=BrainFlowPresets.AUXILIARY_PRESET)
        data_anc     = board.get_board_data(
            preset=BrainFlowPresets.ANCILLARY_PRESET)

        board.stop_stream()

        n_imu = data_default.shape[1]
        n_ppg = data_aux.shape[1]
        n_eda = data_anc.shape[1]

        if n_imu == 0 or n_ppg == 0 or n_eda == 0:
            print(f'  WARNING: empty data  IMU={n_imu} PPG={n_ppg} EDA={n_eda}')
            return None

        save_window(data_default, data_aux, data_anc, save_path)

        if label:
            with open(os.path.join(save_path, 'label.txt'), 'w') as f:
                f.write(label)

        print(f'  Saved — IMU={n_imu}  PPG={n_ppg}  EDA={n_eda} samples')
        return save_path

    except BrainFlowError as e:
        print(f'  Capture error: {e}')
        try:
            board.stop_stream()
        except Exception:
            pass
        return None
    except Exception as e:
        print(f'  Unexpected error: {e}')
        try:
            board.stop_stream()
        except Exception:
            pass
        return None