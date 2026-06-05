# save as plot_ppg.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, find_peaks

ppg_df = pd.read_csv('data/raw/ppg_emotibit.csv')
ppg = ppg_df['PPG_IR'].values.astype(float)
fs = 25

# filter
nyq = fs / 2
sos = butter(4, [0.5/nyq, 8.0/nyq], btype='band', output='sos')
ppg_filt = sosfiltfilt(sos, ppg)

# peaks
peaks, _ = find_peaks(ppg_filt, distance=int(fs*0.33), prominence=50)
t = np.arange(len(ppg_filt)) / fs

plt.figure(figsize=(14, 4))
plt.plot(t, ppg_filt, label='PPG IR filtered')
plt.plot(t[peaks], ppg_filt[peaks], 'rv', markersize=8, label=f'Peaks ({len(peaks)})')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('PPG IR — Peak Detection')
plt.legend()
plt.tight_layout()
plt.savefig('ppg_peaks.png', dpi=150)
print('Saved ppg_peaks.png')