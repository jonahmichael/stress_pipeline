# run_capture.py

# live/run_capture.py
#
# Captures 5 minutes of EmotiBit data and saves it as 3 CSV files:
#   - acc_n_gyro.csv
#   - ppg_emotibit.csv
#   - eda_temp_emotibit.csv
#
# Usage:
#   python run_capture.py

from emotibit_capture import detect_emotibit, capture_session

SAVE_PATH = r"D:\stress_pipeline\hexoskin\emotibit_data"
DURATION_SECONDS = 5 * 60  # 5 minutes


def main():
    board = detect_emotibit()
    try:
        result = capture_session(
            board=board,
            save_path=SAVE_PATH,
            duration_seconds=DURATION_SECONDS,
        )
        if result:
            print(f"\nDone. CSVs saved to: {result}")
        else:
            print("\nCapture failed — no data saved.")
    finally:
        try:
            board.release_session()
        except Exception:
            pass


if __name__ == "__main__":
    main()