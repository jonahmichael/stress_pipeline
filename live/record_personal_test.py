# live/record_personal_test.py
# Guided 3-segment personal test recorder
# Segments: idle -> stress -> driving-type activity

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import datetime
import traceback

from live.emotibit_capture import detect_emotibit, capture_session

BASE_PATH = r'D:\Emotibit-Data\personal_test'

SEGMENTS = [
    {
        'label'    : 'calm',
        'heading'  : 'SEGMENT 1 — IDLE / CALM',
        'instruction': (
            'Sit still and relax.\n'
            '  Do not use your phone.\n'
            '  Breathe normally.\n'
            '  Look straight ahead or close your eyes.'
        ),
        'duration' : 180,   # 3 minutes for now - change to 5 minutes later
    },
    {
        'label'    : 'stress',
        'heading'  : 'SEGMENT 2 — MENTAL STRESS',
        'instruction': (
            'Perform mental arithmetic out loud.\n'
            '  Count backwards from 500 subtracting 7 each time.\n'
            '  Example: 500, 493, 486, 479 ...\n'
            '  Keep going until the timer ends.'
        ),
        'duration' : 180,   # 3 minutes for now - change to 5 minutes later
    },
    {
        'label'    : 'drive',
        'heading'  : 'SEGMENT 3 — DRIVING / ACTIVE',
        'instruction': (
            'Simulate driving conditions.\n'
            '  If in a car: drive normally.\n'
            '  If not: move your arms as if steering,\n'
            '  shift your posture, stay alert and engaged.'
        ),
        'duration' : 180,   # 3 minutes for now - change to 5 minutes later
    },
]


def print_heading(text):
    print()
    print('=' * 55)
    print(f'  {text}')
    print('=' * 55)


def run_personal_test():
    print()
    print('=' * 55)
    print('  PERSONAL STRESS TEST RECORDER')
    print('=' * 55)
    print('  This will record 3 segments of 5 minutes each.')
    print('  Total time: ~15 minutes.')
    print('  Keep the EmotiBit sensor on throughout.')
    print('=' * 55)

    # detect hardware once — reuse for all segments
    board = detect_emotibit(timeout_sec=15)

    ts      = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    saved   = []
    failed  = []

    try:
        for i, seg in enumerate(SEGMENTS):
            print_heading(seg['heading'])
            print()
            print('  Instructions:')
            for line in seg['instruction'].split('\n'):
                print(f'  {line}')
            print()

            input(f'  Press Enter when ready to start {seg["heading"]} ...')
            print()

            save_path = os.path.join(BASE_PATH, f'{ts}_{seg["label"]}')
            result    = capture_session(
                board,
                save_path,
                duration_seconds=seg['duration'],
                label=seg['label'],
            )

            if result:
                print(f'  Segment saved to: {save_path}')
                saved.append(seg['label'])
            else:
                print(f'  WARNING: Segment {seg["label"]} failed to save.')
                failed.append(seg['label'])

            # pause between segments except after last
            if i < len(SEGMENTS) - 1:
                print()
                print('  Take a short break before the next segment.')
                input('  Press Enter when ready to continue...')

    except KeyboardInterrupt:
        print('\n\nRecording stopped by user.')

    except Exception as e:
        print(f'\nUnexpected error: {e}')
        traceback.print_exc()

    finally:
        try:
            board.release_session()
        except Exception:
            pass

        print()
        print('=' * 55)
        print('  RECORDING COMPLETE')
        print('=' * 55)
        print(f'  Saved    : {saved}')
        if failed:
            print(f'  Failed   : {failed}')
        print(f'  Location : {BASE_PATH}')
        print()
        if len(saved) == 3:
            print('  All 3 segments saved successfully.')
            print('  When ready, run fine-tuning to adapt the model to your data.')
        else:
            print(f'  Only {len(saved)}/3 segments saved.')
            print('  Re-run and repeat any missing segments.')
        print('=' * 55)


if __name__ == '__main__':
    run_personal_test()