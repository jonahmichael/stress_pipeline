# pipeline/plot_morphology.py

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


def plot_morphology(stage2b_out, save_dir='plots', label='session'):
    """
    Morphology check plot — called automatically after Stage 2B.
    Panel 1 — PPG Green (seconds 0–10, after bandpass + SVD)
    Panel 2 — RR tachogram (full session, beat number vs IBI ms)
    Panel 3 — EDA decomposed (filtered + SCL tonic + SCR phasic)
    Saved as morphology_<label>.png
    """
    os.makedirs(save_dir, exist_ok=True)

    fs           = stage2b_out['fs']
    time         = stage2b_out['time']
    ppg          = stage2b_out['ppg_green_clean']
    ibi_ms       = stage2b_out['ibi_ms']
    motion_mask  = stage2b_out['motion_mask']
    window_times = stage2b_out['window_times']
    eda_filt     = stage2b_out['eda_filt']
    scl_signal   = stage2b_out['scl_signal']
    scr_signal   = stage2b_out['scr_signal']

    # ── Colours ───────────────────────────────────────────────────
    BLUE  = '#2E86AB'
    RED   = '#E94F37'
    GREEN = '#3BB273'
    GRID  = dict(linestyle='-', alpha=0.25, color='#bbbbbb')
    SPINE = '#cccccc'

    fig, axes = plt.subplots(
        3, 1, figsize=(16, 11),
        gridspec_kw={'hspace': 0.45, 'height_ratios': [1, 1, 1]}
    )
    fig.patch.set_facecolor('white')

    for ax in axes:
        ax.set_facecolor('white')
        ax.grid(True, **GRID)
        for sp in ax.spines.values():
            sp.set_color(SPINE)
            sp.set_linewidth(0.9)
        ax.tick_params(labelsize=11, colors='#333333')

    # ── Panel 1: PPG 0–10s ────────────────────────────────────────
    ax = axes[0]
    samples_10s = int(10 * fs)
    t_ppg  = time[:samples_10s] - time[0]
    ppg_10 = ppg[:samples_10s]

    for i, (flagged, t_win) in enumerate(zip(motion_mask, window_times)):
        if flagged and t_win < 10.0:
            ax.axvspan(t_win, min(t_win + 5.0, 10.0),
                       color='#e74c3c', alpha=0.08, zorder=0)

    ax.plot(t_ppg, ppg_10, color=BLUE, linewidth=1.2, alpha=0.9)
    ax.set_xlim(0, 10)
    ax.set_xlabel('Time  (s)', fontsize=11)
    ax.set_ylabel('Amplitude  (std units)', fontsize=11)
    ax.set_title(
        'PPG Green — After Bandpass (0.5–4 Hz) + SVD Motion Removal  '
        '[0–10s shown]',
        fontsize=12, fontweight='bold', color='#1a1a1a', pad=8
    )
    ax.text(0.99, 0.95,
            '★ Check: smooth rounded hills, ~1 peak/s',
            transform=ax.transAxes, fontsize=9,
            color='#555555', ha='right', va='top')

    # ── Panel 2: RR tachogram ─────────────────────────────────────
    ax = axes[1]
    if len(ibi_ms) > 1:
        beat_num = np.arange(1, len(ibi_ms) + 1)
        ax.plot(beat_num, ibi_ms,
                color=RED, linewidth=1.3, marker='o',
                markersize=3.5, markerfacecolor=RED, alpha=0.85)
        ax.fill_between(beat_num,
                        ibi_ms.min() - 20, ibi_ms,
                        color=RED, alpha=0.08)
        ax.set_xlim(1, len(ibi_ms))
        ax.set_ylim(max(200, ibi_ms.min() - 50),
                    min(2100, ibi_ms.max() + 50))
    else:
        ax.text(0.5, 0.5, 'Insufficient beats for tachogram',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='#888888')

    ax.set_xlabel('Beat number', fontsize=11)
    ax.set_ylabel('RR interval  (ms)', fontsize=11)
    ax.set_title(
        'RR Tachogram — Clean IBIs  (full session)',
        fontsize=12, fontweight='bold', color='#1a1a1a', pad=8
    )
    ax.text(0.99, 0.95,
            '★ Check: stable ~600–1000ms, small variation, no sudden jumps',
            transform=ax.transAxes, fontsize=9,
            color='#555555', ha='right', va='top')

    # ── Panel 3: EDA decomposed ───────────────────────────────────
    ax = axes[2]
    t_eda = time[:len(eda_filt)] - time[0]

    # SCR phasic as green fill
    ax.fill_between(t_eda, 0, scr_signal[:len(t_eda)],
                    color=GREEN, alpha=0.3, label='SCR  (phasic)')
    ax.plot(t_eda, scr_signal[:len(t_eda)],
            color=GREEN, linewidth=0.8, alpha=0.7)

    # filtered EDA as blue line
    ax.plot(t_eda, eda_filt,
            color=BLUE, linewidth=1.2, alpha=0.9,
            label='EDA  (filtered 1 Hz)')

    # SCL tonic as red dashed line
    ax.plot(t_eda, scl_signal[:len(t_eda)],
            color=RED, linewidth=1.5, linestyle='--',
            alpha=0.85, label='SCL  (tonic baseline)')

    ax.set_xlim(t_eda[0], t_eda[-1])
    ax.set_xlabel('Time  (s)', fontsize=11)
    ax.set_ylabel('µS', fontsize=11)
    ax.set_title(
        'EDA — Filtered + BOMP Decomposition  (SCL tonic · SCR phasic)',
        fontsize=12, fontweight='bold', color='#1a1a1a', pad=8
    )
    ax.legend(loc='upper right', fontsize=9, framealpha=0.8)
    ax.text(0.99, 0.05,
            '★ Check: slow SCL drift, smooth SCR bumps',
            transform=ax.transAxes, fontsize=9,
            color='#555555', ha='right', va='bottom')

    # ── Main title ────────────────────────────────────────────────
    fig.suptitle(
        f'Morphology Check  —  {label}  —  After Preprocessing, Before Classification',
        fontsize=13, fontweight='bold', color='#111111', y=0.99
    )

    fname = os.path.join(save_dir, f'morphology_{label}.png')
    fig.savefig(fname, dpi=150, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f'\n  [PLOT]  Morphology check saved → {fname}')
    return fname# pipeline/plot_morphology.py

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


def plot_morphology(stage2b_out, save_dir='plots', label='session'):
    """
    Morphology check plot — called automatically after Stage 2B.
    Panel 1 — PPG Green (seconds 0–10, after bandpass + SVD)
    Panel 2 — RR tachogram (full session, beat number vs IBI ms)
    Panel 3 — EDA decomposed (filtered + SCL tonic + SCR phasic)
    Saved as morphology_<label>.png
    """
    os.makedirs(save_dir, exist_ok=True)

    fs           = stage2b_out['fs']
    time         = stage2b_out['time']
    ppg          = stage2b_out['ppg_green_clean']
    ibi_ms       = stage2b_out['ibi_ms']
    motion_mask  = stage2b_out['motion_mask']
    window_times = stage2b_out['window_times']
    eda_filt     = stage2b_out['eda_filt']
    scl_signal   = stage2b_out['scl_signal']
    scr_signal   = stage2b_out['scr_signal']

    # ── Colours ───────────────────────────────────────────────────
    BLUE  = '#2E86AB'
    RED   = '#E94F37'
    GREEN = '#3BB273'
    GRID  = dict(linestyle='-', alpha=0.25, color='#bbbbbb')
    SPINE = '#cccccc'

    fig, axes = plt.subplots(
        3, 1, figsize=(16, 11),
        gridspec_kw={'hspace': 0.45, 'height_ratios': [1, 1, 1]}
    )
    fig.patch.set_facecolor('white')

    for ax in axes:
        ax.set_facecolor('white')
        ax.grid(True, **GRID)
        for sp in ax.spines.values():
            sp.set_color(SPINE)
            sp.set_linewidth(0.9)
        ax.tick_params(labelsize=11, colors='#333333')

    # ── Panel 1: PPG 0–10s ────────────────────────────────────────
    ax = axes[0]
    samples_10s = int(10 * fs)
    t_ppg  = time[:samples_10s] - time[0]
    ppg_10 = ppg[:samples_10s]

    for i, (flagged, t_win) in enumerate(zip(motion_mask, window_times)):
        if flagged and t_win < 10.0:
            ax.axvspan(t_win, min(t_win + 5.0, 10.0),
                       color='#e74c3c', alpha=0.08, zorder=0)

    ax.plot(t_ppg, ppg_10, color=BLUE, linewidth=1.2, alpha=0.9)
    ax.set_xlim(0, 10)
    ax.set_xlabel('Time  (s)', fontsize=11)
    ax.set_ylabel('Amplitude  (std units)', fontsize=11)
    ax.set_title(
        'PPG Green — After Bandpass (0.5–4 Hz) + SVD Motion Removal  '
        '[0–10s shown]',
        fontsize=12, fontweight='bold', color='#1a1a1a', pad=8
    )
    ax.text(0.99, 0.95,
            '★ Check: smooth rounded hills, ~1 peak/s',
            transform=ax.transAxes, fontsize=9,
            color='#555555', ha='right', va='top')

    # ── Panel 2: RR tachogram ─────────────────────────────────────
    ax = axes[1]
    if len(ibi_ms) > 1:
        beat_num = np.arange(1, len(ibi_ms) + 1)
        ax.plot(beat_num, ibi_ms,
                color=RED, linewidth=1.3, marker='o',
                markersize=3.5, markerfacecolor=RED, alpha=0.85)
        ax.fill_between(beat_num,
                        ibi_ms.min() - 20, ibi_ms,
                        color=RED, alpha=0.08)
        ax.set_xlim(1, len(ibi_ms))
        ax.set_ylim(max(200, ibi_ms.min() - 50),
                    min(2100, ibi_ms.max() + 50))
    else:
        ax.text(0.5, 0.5, 'Insufficient beats for tachogram',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='#888888')

    ax.set_xlabel('Beat number', fontsize=11)
    ax.set_ylabel('RR interval  (ms)', fontsize=11)
    ax.set_title(
        'RR Tachogram — Clean IBIs  (full session)',
        fontsize=12, fontweight='bold', color='#1a1a1a', pad=8
    )
    ax.text(0.99, 0.95,
            '★ Check: stable ~600–1000ms, small variation, no sudden jumps',
            transform=ax.transAxes, fontsize=9,
            color='#555555', ha='right', va='top')

    # ── Panel 3: EDA decomposed ───────────────────────────────────
    ax = axes[2]
    t_eda = time[:len(eda_filt)] - time[0]

    # SCR phasic as green fill
    ax.fill_between(t_eda, 0, scr_signal[:len(t_eda)],
                    color=GREEN, alpha=0.3, label='SCR  (phasic)')
    ax.plot(t_eda, scr_signal[:len(t_eda)],
            color=GREEN, linewidth=0.8, alpha=0.7)

    # filtered EDA as blue line
    ax.plot(t_eda, eda_filt,
            color=BLUE, linewidth=1.2, alpha=0.9,
            label='EDA  (filtered 1 Hz)')

    # SCL tonic as red dashed line
    ax.plot(t_eda, scl_signal[:len(t_eda)],
            color=RED, linewidth=1.5, linestyle='--',
            alpha=0.85, label='SCL  (tonic baseline)')

    ax.set_xlim(t_eda[0], t_eda[-1])
    ax.set_xlabel('Time  (s)', fontsize=11)
    ax.set_ylabel('µS', fontsize=11)
    ax.set_title(
        'EDA — Filtered + BOMP Decomposition  (SCL tonic · SCR phasic)',
        fontsize=12, fontweight='bold', color='#1a1a1a', pad=8
    )
    ax.legend(loc='upper right', fontsize=9, framealpha=0.8)
    ax.text(0.99, 0.05,
            '★ Check: slow SCL drift, smooth SCR bumps',
            transform=ax.transAxes, fontsize=9,
            color='#555555', ha='right', va='bottom')

    # ── Main title ────────────────────────────────────────────────
    fig.suptitle(
        f'Morphology Check  —  {label}  —  After Preprocessing, Before Classification',
        fontsize=13, fontweight='bold', color='#111111', y=0.99
    )

    fname = os.path.join(save_dir, f'morphology_{label}.png')
    fig.savefig(fname, dpi=150, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f'\n  [PLOT]  Morphology check saved → {fname}')
    return fname