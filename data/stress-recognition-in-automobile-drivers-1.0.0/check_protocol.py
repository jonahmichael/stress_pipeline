# check_protocol.py
# DriveDB protocol boundaries from the original paper
# Healey & Picard 2005 - "Detecting Stress During Real-World Driving"

import wfdb
import numpy as np
import os

data_dir = r'D:\stress_pipeline\data\stress-recognition-in-automobile-drivers-1.0.0'

# Read header files to understand recording structure
for rec_id in ['drive02', 'drive05', 'drive06']:
    path = os.path.join(data_dir, rec_id)
    rec  = wfdb.rdrecord(path)
    fs   = rec.fs
    dur  = rec.sig_len / fs / 60

    print(f'\n=== {rec_id} — {dur:.1f} min ===')

    # check marker channel more carefully
    if 'marker' in rec.sig_name:
        idx    = rec.sig_name.index('marker')
        marker = rec.p_signal[:, idx]

        # look at start, middle, end
        print('  Marker sample values:')
        print(f'    t=0    min : {marker[:int(fs*60)].mean():.2f}')
        print(f'    t=10   min : {marker[int(fs*600):int(fs*660)].mean():.2f}')
        print(f'    t=20   min : {marker[int(fs*1200):int(fs*1260)].mean():.2f}')
        print(f'    t=30   min : {marker[int(fs*1800):int(fs*1860)].mean():.2f}')
        print(f'    t=40   min : {marker[int(fs*2400):int(fs*2460)].mean():.2f}')
        if dur > 50:
            print(f'    t=50   min : {marker[int(fs*3000):int(fs*3060)].mean():.2f}')
        if dur > 60:
            print(f'    t=60   min : {marker[int(fs*3600):int(fs*3660)].mean():.2f}')

    # print .hea file contents directly
    hea_path = path + '.hea'
    print(f'\n  Header file ({rec_id}.hea):')
    with open(hea_path, 'r') as f:
        print(f.read())