# inspect_markers.py
import wfdb
import numpy as np

data_dir = r'D:\stress_pipeline\data\stress-recognition-in-automobile-drivers-1.0.0'
import os

# inspect marker channel for a few records
for rec_id in ['drive02', 'drive05', 'drive06']:
    path = os.path.join(data_dir, rec_id)
    rec  = wfdb.rdrecord(path)

    print(f'\n=== {rec_id} ===')
    print(f'  Signals : {rec.sig_name}')
    print(f'  fs      : {rec.fs} Hz')
    print(f'  Duration: {rec.sig_len / rec.fs / 60:.1f} min')

    if 'marker' in rec.sig_name:
        idx = rec.sig_name.index('marker')
        marker = rec.p_signal[:, idx]
        unique_vals = np.unique(marker[~np.isnan(marker)])
        print(f'  Marker unique values : {unique_vals}')

        # find transitions
        transitions = np.where(np.diff(marker) != 0)[0]
        print(f'  Transitions at samples: {transitions[:20]}')
        print(f'  Values around transitions:')
        for t in transitions[:10]:
            t_sec = t / rec.fs
            print(f'    sample={t}  t={t_sec:.1f}s  '
                  f'before={marker[t]:.0f}  after={marker[t+1]:.0f}')

    if 'hand GSR' in rec.sig_name:
        idx = rec.sig_name.index('hand GSR')
        gsr = rec.p_signal[:, idx]
        print(f'  GSR range: {np.nanmin(gsr):.4f} -> {np.nanmax(gsr):.4f}')

    if 'HR' in rec.sig_name:
        idx = rec.sig_name.index('HR')
        hr  = rec.p_signal[:, idx]
        print(f'  HR range : {np.nanmin(hr):.1f} -> {np.nanmax(hr):.1f} bpm')