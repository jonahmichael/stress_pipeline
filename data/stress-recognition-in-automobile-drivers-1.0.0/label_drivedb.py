# label_drivedb.py
import wfdb
import numpy as np
import os

data_dir = r'D:\stress_pipeline\data\stress-recognition-in-automobile-drivers-1.0.0'

# Records with marker channel (skip drive01, drive03)
RECORDS = [
    'drive02', 'drive04', 'drive05', 'drive06', 'drive07',
    'drive08', 'drive09', 'drive10', 'drive11', 'drive12',
    'drive13', 'drive14', 'drive15', 'drive16', 'drive17a', 'drive17b'
]

# Speed thresholds (km/h)
REST_MAX    =  5.0   # nearly stationary
CITY_MAX    = 40.0   # slow city traffic
HIGHWAY_MIN = 40.0   # highway speed

# Labels
LABEL_REST    = 1
LABEL_CITY    = 2
LABEL_HIGHWAY = 0


def get_speed_from_marker(rec):
    """Extract speed signal from marker channel."""
    if 'marker' in rec.sig_name:
        idx = rec.sig_name.index('marker')
        return rec.p_signal[:, idx]
    return None


def smooth_speed(speed, fs, window_sec=10):
    """Moving average to smooth speed for labeling."""
    win = int(fs * window_sec)
    pad = np.pad(speed, (win//2, win//2), mode='edge')
    return np.convolve(pad, np.ones(win)/win, mode='valid')[:len(speed)]


def speed_to_label(speed_smooth):
    """Convert speed value to stress label."""
    if speed_smooth < REST_MAX:
        return LABEL_REST
    elif speed_smooth < CITY_MAX:
        return LABEL_CITY
    else:
        return LABEL_HIGHWAY


def label_record(rec_id):
    path   = os.path.join(data_dir, rec_id)
    rec    = wfdb.rdrecord(path)
    fs     = rec.fs
    speed  = get_speed_from_marker(rec)

    if speed is None:
        print(f'{rec_id}: no marker channel, skipping')
        return None

    speed_smooth = smooth_speed(np.nan_to_num(speed), fs)
    labels_raw   = np.array([speed_to_label(s) for s in speed_smooth])

    # count per label
    total = len(labels_raw)
    n_rest    = (labels_raw == LABEL_REST).sum()
    n_city    = (labels_raw == LABEL_CITY).sum()
    n_highway = (labels_raw == LABEL_HIGHWAY).sum()

    print(f'{rec_id:<12} | '
          f'rest={n_rest/total*100:.0f}%  '
          f'city={n_city/total*100:.0f}%  '
          f'highway={n_highway/total*100:.0f}%  '
          f'| {rec.sig_len/fs/60:.0f} min')

    return {
        'rec_id'       : rec_id,
        'fs'           : fs,
        'labels'       : labels_raw,
        'speed'        : speed_smooth,
        'sig_name'     : rec.sig_name,
        'signal'       : rec.p_signal,
        'duration_min' : rec.sig_len / fs / 60,
    }


if __name__ == '__main__':
    print('Record       | Rest%  City%  Highway%  | Duration')
    print('-' * 58)
    results = {}
    for rec_id in RECORDS:
        result = label_record(rec_id)
        if result:
            results[rec_id] = result

    # label distribution summary
    all_labels = np.concatenate([r['labels'] for r in results.values()])
    total = len(all_labels)
    print(f'\nOverall label distribution:')
    print(f'  REST    (1): {(all_labels==1).sum()/total*100:.1f}%')
    print(f'  CITY    (2): {(all_labels==2).sum()/total*100:.1f}%')
    print(f'  HIGHWAY (0): {(all_labels==0).sum()/total*100:.1f}%')
    print(f'  Total samples: {total:,}')