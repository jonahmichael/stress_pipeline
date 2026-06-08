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


def detect_emotibit(timeout_sec=15):
    """
    Try to connect to EmotiBit within timeout_sec seconds.
    Prints a dot every second while waiting.
    Returns (board, device_info) if found, raises SystemExit if not.
    """
    BoardShim.disable_board_logger()
    params   = BrainFlowInputParams()
    board_id = BoardIds.EMOTIBIT_BOARD.value
    board    = BoardShim(board_id, params)

    print(f'Searching for EmotiBit', end='', flush=True)

    start = time.time()
    last_dot = start

    while True:
        now = time.time()
        elapsed = now - start

        # print a dot every second
        if now - last_dot >= 1.0:
            print('.', end='', flush=True)
            last_dot = now

        # try to connect
        try:
            board.prepare_session()
            # get device info string
            try:
                info = BoardShim.get_device_name(board_id)
            except Exception:
                info = 'EMOTIBIT'

            print(f'\n\nEMOBITIT {info} detected ({elapsed:.1f}s)\n')
            return board

        except BrainFlowError:
            if elapsed >= timeout_sec:
                print(f'\n\nUnable to detect EmotiBit after {timeout_sec}s.')
                print('Check that:')
                print('  - EmotiBit is powered on')
                print('  - WiFi is connected to the same network')
                print('  - EmotiBit app is running on the device')
                sys.exit(1)
            time.sleep(0.5)


def countdown(duration_sec, label=''):
    """Show a live countdown timer."""
    for remaining in range(duration_sec, 0, -1):
        mins = remaining // 60
        secs = remaining % 60
        line = f'\r  {label}  {mins:02d}:{secs:02d} remaining   '
        print(line, end='', flush=True)
        time.sleep(1)
    print(f'\r  {label}  00:00 — done!          ')


def save_window(data_default, data_aux, data_anc, save_path):
    """Save one window of data as three CSVs."""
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
    Capture one session using an already-connected board.
    Returns save_path on success, None on failure.
    """
    os.makedirs(save_path, exist_ok=True)

    try:
        board.start_stream()
        countdown(duration_seconds, label=label or 'Recording')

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
            print(f'  WARNING: empty data received '
                  f'(IMU={n_imu} PPG={n_ppg} EDA={n_eda})')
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