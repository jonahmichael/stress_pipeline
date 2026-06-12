# save as plot_signals.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import sys


# --------------------------------------------------
# INPUT FILES
# --------------------------------------------------
ppg_file = sys.argv[1]
eda_file = sys.argv[2]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
ppg_df = pd.read_csv(ppg_file)
eda_df = pd.read_csv(eda_file)


# --------------------------------------------------
# EXTRACT SIGNALS
# --------------------------------------------------
ppg = ppg_df["PPG_IR"].astype(float).values
eda = eda_df["EDA"].astype(float).values
temp = eda_df["Temp_1"].astype(float).values


# --------------------------------------------------
# FILTERS
# --------------------------------------------------
def bandpass(signal, fs, low, high, order=4):
    nyq = fs / 2
    sos = butter(
        order,
        [low / nyq, high / nyq],
        btype="band",
        output="sos"
    )
    return sosfiltfilt(sos, signal)


def lowpass(signal, fs, cutoff, order=4):
    nyq = fs / 2
    sos = butter(
        order,
        cutoff / nyq,
        btype="low",
        output="sos"
    )
    return sosfiltfilt(sos, signal)


# --------------------------------------------------
# SAMPLING RATES
# --------------------------------------------------
FS_PPG = 25
FS_EDA = 15


# --------------------------------------------------
# FILTER SIGNALS
# --------------------------------------------------
ppg_filt = bandpass(ppg, FS_PPG, 0.5, 8.0)

eda_filt = lowpass(eda, FS_EDA, 1.0)

temp_filt = lowpass(temp, FS_EDA, 0.5)


# --------------------------------------------------
# TIME AXES
# --------------------------------------------------
t_ppg = np.arange(len(ppg_filt)) / FS_PPG
t_eda = np.arange(len(eda_filt)) / FS_EDA
t_temp = np.arange(len(temp_filt)) / FS_EDA


# --------------------------------------------------
# PLOT
# --------------------------------------------------
fig, axes = plt.subplots(
    3,
    1,
    figsize=(20, 12)
)

fig.suptitle(
    "EmotiBit Morphology Comparison",
    fontsize=20,
    fontweight="bold"
)


# --------------------------------------------------
# PPG
# --------------------------------------------------
axes[0].plot(
    t_ppg,
    ppg_filt,
    linewidth=1.4
)

axes[0].set_title("PPG IR", fontsize=14)
axes[0].set_ylabel("Amplitude")
axes[0].grid(True, alpha=0.4)


# --------------------------------------------------
# EDA
# --------------------------------------------------
axes[1].plot(
    t_eda,
    eda_filt,
    linewidth=1.4
)

axes[1].set_title("EDA", fontsize=14)
axes[1].set_ylabel("Amplitude")
axes[1].grid(True, alpha=0.4)


# --------------------------------------------------
# TEMPERATURE
# --------------------------------------------------
axes[2].plot(
    t_temp,
    temp_filt,
    linewidth=1.4
)

axes[2].set_title("Temperature", fontsize=14)
axes[2].set_ylabel("°C")
axes[2].set_xlabel("Time (s)")
axes[2].grid(True, alpha=0.4)


plt.tight_layout(rect=[0, 0, 1, 0.97])

output_file = "signal_morphology.png"

plt.savefig(
    output_file,
    dpi=250,
    bbox_inches="tight"
)

print(f"Saved {output_file}")