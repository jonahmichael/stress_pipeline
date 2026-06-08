# plot_session.py
# Run this after a live session to visualize and verify the saved data
# Usage: python plot_session.py
#    or: python plot_session.py "D:\Emotibit-Data\live_sessions\window_20260608_120000"

import os
import sys
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ── Helper ────────────────────────────────────────────────────────────────────

def find_latest_window(base_path):
    """Find the most recently saved window folder."""
    folders = sorted(glob.glob(os.path.join(base_path, 'window_*')))
    if not folders:
        return None
    return folders[-1]


def find_latest_summary(base_path):
    """Find the most recently saved session summary JSON."""
    files = sorted(glob.glob(os.path.join(base_path, 'summary_*.json')))
    if not files:
        return None
    return files[-1]


def load_window(window_path):
    """Load the three CSVs from a window folder."""
    eda_path = os.path.join(window_path, 'eda_temp_emotibit.csv')
    ppg_path = os.path.join(window_path, 'ppg_emotibit.csv')
    imu_path = os.path.join(window_path, 'acc_n_gyro.csv')

    missing = [p for p in [eda_path, ppg_path, imu_path]
               if not os.path.exists(p)]
    if missing:
        print(f'Missing files: {missing}')
        return None, None, None

    eda = pd.read_csv(eda_path)
    ppg = pd.read_csv(ppg_path)
    imu = pd.read_csv(imu_path)
    return eda, ppg, imu


# ── Single window plot ────────────────────────────────────────────────────────

def plot_window(window_path):
    """
    Plot raw signals from one window folder.
    Shows EDA, PPG (3 channels), accelerometer, gyroscope.
    """
    print(f'Plotting window: {window_path}')
    eda, ppg, imu = load_window(window_path)
    if eda is None:
        print('Could not load data.')
        return

    # build time axes in seconds
    def time_axis(df):
        t = df['Timestamp'].values.astype(float)
        return t - t[0]

    t_eda = time_axis(eda)
    t_ppg = time_axis(ppg)
    t_imu = time_axis(imu)

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'Signal Verification — {os.path.basename(window_path)}',
                 fontsize=13, fontweight='bold')

    gs = gridspec.GridSpec(5, 1, hspace=0.5)

    # 1. EDA
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t_eda, eda['EDA'].values, color='steelblue', linewidth=0.8)
    ax1.set_ylabel('EDA (µS)')
    ax1.set_title('EDA — Electrodermal Activity')
    ax1.set_xlabel('Time (s)')
    _add_quality_band(ax1, eda['EDA'].values, t_eda)

    # 2. PPG — all 3 channels
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(t_ppg, ppg['PPG_IR'].values,    color='red',
             linewidth=0.6, label='IR',    alpha=0.8)
    ax2.plot(t_ppg, ppg['PPG_Red'].values,   color='darkred',
             linewidth=0.6, label='Red',   alpha=0.8)
    ax2.plot(t_ppg, ppg['PPG_Green'].values, color='green',
             linewidth=0.6, label='Green', alpha=0.8)
    ax2.set_ylabel('Amplitude (ADC)')
    ax2.set_title('PPG — Photoplethysmography (IR / Red / Green)')
    ax2.set_xlabel('Time (s)')
    ax2.legend(loc='upper right', fontsize=8)

    # 3. Accelerometer
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(t_imu, imu['Accel_X'].values, linewidth=0.6,
             label='X', color='royalblue')
    ax3.plot(t_imu, imu['Accel_Y'].values, linewidth=0.6,
             label='Y', color='darkorange')
    ax3.plot(t_imu, imu['Accel_Z'].values, linewidth=0.6,
             label='Z', color='green')
    ax3.set_ylabel('g')
    ax3.set_title('Accelerometer (X / Y / Z)')
    ax3.set_xlabel('Time (s)')
    ax3.legend(loc='upper right', fontsize=8)

    # 4. Gyroscope
    ax4 = fig.add_subplot(gs[3])
    ax4.plot(t_imu, imu['Gyro_X'].values, linewidth=0.6,
             label='X', color='royalblue')
    ax4.plot(t_imu, imu['Gyro_Y'].values, linewidth=0.6,
             label='Y', color='darkorange')
    ax4.plot(t_imu, imu['Gyro_Z'].values, linewidth=0.6,
             label='Z', color='green')
    ax4.set_ylabel('°/s')
    ax4.set_title('Gyroscope (X / Y / Z)')
    ax4.set_xlabel('Time (s)')
    ax4.legend(loc='upper right', fontsize=8)

    # 5. Acceleration magnitude with motion threshold
    acc_mag = np.sqrt(
        imu['Accel_X'].values**2 +
        imu['Accel_Y'].values**2 +
        imu['Accel_Z'].values**2
    )
    ax5 = fig.add_subplot(gs[4])
    ax5.plot(t_imu, acc_mag, linewidth=0.7,
             color='purple', label='|acc|')
    ax5.axhline(1.5, color='red', linestyle='--',
                linewidth=1.0, label='Motion threshold (1.5g)')
    ax5.fill_between(t_imu, acc_mag, 1.5,
                     where=(acc_mag > 1.5),
                     color='red', alpha=0.2, label='Contaminated')
    ax5.set_ylabel('g')
    ax5.set_title('Acceleration Magnitude — Motion Detection')
    ax5.set_xlabel('Time (s)')
    ax5.legend(loc='upper right', fontsize=8)

    plt.tight_layout()

    out_path = os.path.join(window_path, 'signal_verification.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')
    plt.show()


def _add_quality_band(ax, signal, t):
    """Shade EDA regions where std is very low (possible flatline)."""
    fs  = 15
    win = fs * 5
    for i in range(0, len(signal) - win, win):
        if np.std(signal[i:i+win]) < 0.00003:
            ax.axvspan(t[i], t[min(i+win, len(t)-1)],
                       color='orange', alpha=0.3)


# ── Session summary plot ──────────────────────────────────────────────────────

def plot_session_summary(json_path):
    """
    Plot stress probability over time across all windows in a session.
    """
    print(f'Plotting session summary: {json_path}')

    with open(json_path, 'r') as f:
        session = json.load(f)

    windows = session.get('windows', [])
    if not windows:
        print('No windows found in summary.')
        return

    df = pd.DataFrame(windows)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle(
        f'Session Summary — {session["session_time"]}\n'
        f'{session["total_windows"]} windows  |  '
        f'Mean stress prob: {session["mean_stress_prob"]:.2f}',
        fontsize=12, fontweight='bold'
    )

    # stress probability over time
    ax1 = axes[0]
    colors = ['tomato' if l == 1 else 'steelblue'
              for l in df['label']]
    ax1.bar(df['window'], df['prob'], color=colors,
            edgecolor='white', linewidth=0.5)
    ax1.axhline(0.5, color='black', linestyle='--',
                linewidth=1.0, label='Decision boundary (0.5)')
    ax1.set_ylim(0, 1)
    ax1.set_ylabel('Stress Probability')
    ax1.set_xlabel('Window Number')
    ax1.set_title('Stress Probability per Window  '
                  '(red = STRESS, blue = CALM)')
    ax1.legend(fontsize=8)

    # rolling average
    if len(df) >= 3:
        roll = df['prob'].rolling(window=3, min_periods=1).mean()
        ax1.plot(df['window'], roll, color='black',
                 linewidth=1.5, linestyle='-',
                 label='3-window rolling avg')
        ax1.legend(fontsize=8)

    # label distribution pie
    ax2 = axes[1]
    n_stress = (df['label'] == 1).sum()
    n_calm   = (df['label'] == 0).sum()
    ax2.pie(
        [n_calm, n_stress],
        labels=[f'CALM ({n_calm})', f'STRESS ({n_stress})'],
        colors=['steelblue', 'tomato'],
        autopct='%1.0f%%',
        startangle=90,
        textprops={'fontsize': 11}
    )
    ax2.set_title('Label Distribution')

    plt.tight_layout()

    out_path = json_path.replace('.json', '_plot.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    BASE_PATH = r'D:\Emotibit-Data\live_sessions'

    # if a specific path is passed as argument use that
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.isdir(target):
            plot_window(target)
        elif target.endswith('.json'):
            plot_session_summary(target)
        else:
            print(f'Unknown path type: {target}')
        sys.exit(0)

    # otherwise auto-detect latest window and latest summary
    print('No path specified — using latest saved data\n')

    latest_window = find_latest_window(BASE_PATH)
    if latest_window:
        print(f'Latest window : {latest_window}')
        plot_window(latest_window)
    else:
        print('No window folders found in', BASE_PATH)

    latest_summary = find_latest_summary(BASE_PATH)
    if latest_summary:
        print(f'\nLatest summary: {latest_summary}')
        plot_session_summary(latest_summary)
    else:
        print('No session summary JSON found in', BASE_PATH)