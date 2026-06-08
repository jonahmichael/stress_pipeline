# live/run_live.py
# Run this to capture + process + predict in real time

# live/run_live.py
# Continuous live stress detection — capture -> process -> predict -> repeat

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import datetime
import traceback
import pandas as pd

from live.emotibit_capture import detect_emotibit, capture_session
from models.xgboost_stress import predict_single

BASE_PATH      = r'D:\Emotibit-Data\live_sessions'
WINDOW_SECONDS = 300
MODEL_PATH     = r'D:\stress_pipeline\models\xgboost_drivedb.json'


def process_window(window_path):
    """Run the full pipeline on one captured window."""
    import config
    config.EDA_FILE = os.path.join(window_path, 'eda_temp_emotibit.csv')
    config.PPG_FILE = os.path.join(window_path, 'ppg_emotibit.csv')
    config.IMU_FILE = os.path.join(window_path, 'acc_n_gyro.csv')

    import pipeline.stage1_quality as s1
    s1.EDA_FILE = config.EDA_FILE
    s1.PPG_FILE = config.PPG_FILE
    s1.IMU_FILE = config.IMU_FILE

    try:
        from pipeline.stage2_filtering   import run_stage2
        from pipeline.stage3_artifacts   import run_stage3
        from pipeline.stage4_decomposition import run_stage4
        from pipeline.stage5_segmentation  import run_stage5

        s1_out = s1.run_stage1()
        s2_out = run_stage2(s1_out)
        s3_out = run_stage3(s2_out)
        s4_out = run_stage4(s3_out)
        s5_out = run_stage5(s4_out)
        return s5_out['features_raw'], s5_out['validation']

    except Exception as e:
        print(f'  Pipeline error: {e}')
        traceback.print_exc()
        return None, None


def print_result(window_num, label, prob, validation, timestamp):
    bar      = '#' * int(prob * 20)
    empty    = '-' * (20 - int(prob * 20))
    state    = 'STRESS' if label == 1 else 'CALM'
    issues   = validation.get('issues', []) if validation else ['pipeline failed']

    print()
    print('=' * 55)
    print(f'  Window {window_num}  |  {timestamp}')
    print(f'  Result     :  {state}')
    print(f'  Stress prob:  [{bar}{empty}]  {prob:.2f}')
    if issues:
        print(f'  Notes      :  {", ".join(issues)}')
    print('=' * 55)


def run_live(window_seconds=WINDOW_SECONDS, n_windows=None):
    print()
    print('=' * 55)
    print('  LIVE STRESS DETECTION')
    print('=' * 55)
    print(f'  Window   : {window_seconds}s')
    print(f'  Save to  : {BASE_PATH}')
    print(f'  Press Ctrl+C to stop')
    print('=' * 55)
    print()

    # detect hardware
    board = detect_emotibit(timeout_sec=15)

    os.makedirs(BASE_PATH, exist_ok=True)
    results      = []
    window_count = 0

    try:
        while True:
            if n_windows and window_count >= n_windows:
                break

            ts        = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            save_path = os.path.join(BASE_PATH, f'window_{ts}')

            print(f'\nWindow {window_count + 1} — starting capture')
            result = capture_session(board, save_path,
                                     duration_seconds=window_seconds,
                                     label=None)

            if result is None:
                print('  Capture failed — skipping this window')
                window_count += 1
                continue

            print('  Processing...')
            features, validation = process_window(save_path)

            if features is None:
                print('  Processing failed — skipping prediction')
                window_count += 1
                continue

            label, prob = predict_single(features, model_path=MODEL_PATH)
            print_result(window_count + 1, label, prob, validation, ts)

            results.append({
                'window' : window_count + 1,
                'time'   : ts,
                'label'  : label,
                'prob'   : round(prob, 4),
                'path'   : save_path,
            })

            window_count += 1

    except KeyboardInterrupt:
        print('\n\nStopped by user.')

    except Exception as e:
        print(f'\nUnexpected error: {e}')
        traceback.print_exc()

    finally:
        try:
            board.release_session()
        except Exception:
            pass

        if results:
            import json
            df = pd.DataFrame(results)

            print('\n── Session Summary ──')
            print(f'  Total windows  : {len(df)}')
            print(f'  Stress windows : {(df["label"]==1).sum()}')
            print(f'  Calm windows   : {(df["label"]==0).sum()}')
            print(f'  Mean stress    : {df["prob"].mean():.2f}')

            session_ts   = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            summary_base = os.path.join(BASE_PATH, f'summary_{session_ts}')

            # save CSV
            csv_path = summary_base + '.csv'
            df.to_csv(csv_path, index=False)
            print(f'  CSV saved      : {csv_path}')

            # save JSON
            session_data = {
                'session_time'    : session_ts,
                'total_windows'   : len(df),
                'stress_windows'  : int((df['label']==1).sum()),
                'calm_windows'    : int((df['label']==0).sum()),
                'mean_stress_prob': round(float(df['prob'].mean()), 4),
                'windows'         : results,
            }
            json_path = summary_base + '.json'
            with open(json_path, 'w') as f:
                json.dump(session_data, f, indent=2)
            print(f'  JSON saved     : {json_path}')

        else:
            print('\nNo windows completed — nothing to save.')

if __name__ == '__main__':
    run_live()