# explore_drivedb.py
import wfdb
import numpy as np
import os

data_dir = r'D:\stress_pipeline\data\stress-recognition-in-automobile-drivers-1.0.0'

# inspect first record in detail
rec_name = os.path.join(data_dir, 'drive01')
record = wfdb.rdrecord(rec_name)

print('=== drive01 ===')
print(f'  Signals      : {record.sig_name}')
print(f'  Sample rate  : {record.fs} Hz')
print(f'  Duration     : {record.sig_len / record.fs / 60:.1f} minutes')
print(f'  Shape        : {record.p_signal.shape}')
print(f'  Units        : {record.units}')
print()

# check for annotations (stress labels)
try:
    ann = wfdb.rdann(rec_name, 'markers')
    print(f'  Annotations  : {len(ann.sample)} markers')
    print(f'  Marker types : {set(ann.aux_note)}')
    print(f'  First 10     : {list(zip(ann.sample[:10], ann.aux_note[:10]))}')
except Exception as e:
    print(f'  Annotations  : not found ({e})')

print()

# quick scan all records for signal availability
print('=== All Records — Signal Summary ===')
records = [f'drive{str(i).zfill(2)}' for i in range(1, 17)] + ['drive17a', 'drive17b']

for r in records:
    path = os.path.join(data_dir, r)
    try:
        rec = wfdb.rdrecord(path)
        mins = rec.sig_len / rec.fs / 60
        print(f'  {r:<12} signals={rec.sig_name}  fs={rec.fs}Hz  {mins:.1f}min')
    except Exception as e:
        print(f'  {r:<12} ERROR: {e}')