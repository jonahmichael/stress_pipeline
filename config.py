# config.py

# Sample rates (confirmed from data)
FS_EDA = 15       # Hz
FS_PPG = 25       # Hz
FS_IMU = 25       # Hz

# Windowing
WINDOW_SEC = 60
OVERLAP = 0.5     # 50% overlap → new window every 30s

# File paths
EDA_FILE = 'data/raw/eda_temp_emotibit.csv'
PPG_FILE = 'data/raw/ppg_emotibit.csv'
IMU_FILE = 'data/raw/acc_n_gyro.csv'

# Stage 1 — Quality thresholds
EDA_FLATLINE_STD    = 0.00003   # below this = flatline
EDA_SQI_WINDOW_SEC  = 5         # seconds per SQI check window
PPG_SNR_THRESHOLD   = -5.0      # dB — below this = bad window
STATIONARY_THRESH_G = 1.05      # g — for gyro drift correction

# Stage 2 — Filter cutoffs
EDA_LP_CUTOFF  = 1.0    # Hz
PPG_BP_LOW     = 0.5    # Hz
PPG_BP_HIGH    = 8.0    # Hz
IMU_LP_CUTOFF  = 5.0    # Hz
FILTER_ORDER   = 4

# Stage 3 — Artifact rejection
MOTION_THRESH_G = 1.5   # g — spike rejection threshold

# Stage 4 — Peak detection
# CRITICAL: PPG is normalized (std=1) after Stage 2.
# Prominence must be a fraction of p2p amplitude, NOT a raw ADC value.
# The old value of 50 was tuned for raw ADC scale (range ~50000-120000)
# and finds ZERO peaks on a normalized signal (range ~-3 to +3).
# This is now used only as a floor fallback inside detect_ppg_peaks().
PPG_PEAK_PROMINENCE = 0.1   # std units — floor only; adaptive 8% p2p used first
FS_COMMON = 15