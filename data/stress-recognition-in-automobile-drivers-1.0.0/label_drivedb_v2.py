# label_drivedb_v2.py
# Segment boundaries from Akbas 2011, verified by El Haouij 2018
# Labels: 0=rest/low stress, 1=highway/medium, 2=city/high stress
# Times in MINUTES

SEGMENT_TABLE = {
    'drive02' : [('rest',0,4),    ('city',5,30),  ('highway',31,44), ('city',45,84)],
    'drive04' : [('rest',0,5),    ('highway',6,25),('city',26,50),   ('highway',51,65),('city',66,82)],
    'drive05' : [('rest',0,5),    ('city',6,30),  ('highway',31,50), ('city',51,84)],
    'drive06' : [('rest',0,5),    ('city',6,25),  ('highway',26,45), ('city',46,81)],
    'drive07' : [('rest',0,5),    ('city',6,28),  ('highway',29,50), ('city',51,89)],
    'drive08' : [('rest',0,5),    ('highway',6,24),('city',25,48),   ('highway',49,65),('city',66,81)],
    'drive09' : [('rest',0,5),    ('city',6,25),  ('highway',26,45), ('city',46,71)],
    'drive10' : [('rest',0,5),    ('city',6,28),  ('highway',29,50), ('city',51,81)],
    'drive11' : [('rest',0,5),    ('city',6,28),  ('highway',29,50), ('city',51,81)],
    'drive12' : [('rest',0,5),    ('highway',6,24),('city',25,48),   ('highway',49,65),('city',66,83)],
    'drive13' : [('rest',0,5),    ('city',6,28),  ('highway',29,48), ('city',49,80)],
    'drive14' : [('rest',0,5),    ('city',6,28),  ('highway',29,50), ('city',51,80)],
    'drive15' : [('rest',0,5),    ('city',6,28),  ('highway',29,50), ('city',51,78)],
    'drive16' : [('rest',0,5),    ('highway',6,22),('city',23,45),   ('highway',46,55),('city',56,65)],
    'drive17a': [('rest',0,5),    ('city',6,29)],
    'drive17b': [('highway',0,12),('city',13,25)],
}

LABEL_MAP = {'rest': 0, 'highway': 1, 'city': 2}

import wfdb
import numpy as np
import os

data_dir = r'D:\stress_pipeline\data\stress-recognition-in-automobile-drivers-1.0.0'


def make_label_array(rec_id, n_samples, fs):
    segments  = SEGMENT_TABLE.get(rec_id, [])
    labels    = np.full(n_samples, -1, dtype=int)  # -1 = unlabeled
    for seg_type, t_start, t_end in segments:
        s = int(t_start * 60 * fs)
        e = int(min(t_end   * 60 * fs, n_samples))
        labels[s:e] = LABEL_MAP[seg_type]
    return labels


def summarize_labels(rec_id, labels):
    total    = len(labels)
    labeled  = (labels >= 0).sum()
    n_rest   = (labels == 0).sum()
    n_hwy    = (labels == 1).sum()
    n_city   = (labels == 2).sum()
    print(f'{rec_id:<12} | '
          f'rest={n_rest/total*100:.0f}%  '
          f'hwy={n_hwy/total*100:.0f}%  '
          f'city={n_city/total*100:.0f}%  '
          f'unlabeled={((labels<0).sum())/total*100:.0f}%')


if __name__ == '__main__':
    print('Record       | Rest%  Hwy%  City%  Unlabeled%')
    print('-' * 58)
    all_labels = []
    for rec_id in SEGMENT_TABLE:
        path   = os.path.join(data_dir, rec_id)
        rec    = wfdb.rdrecord(path)
        labels = make_label_array(rec_id, rec.sig_len, rec.fs)
        summarize_labels(rec_id, labels)
        all_labels.append(labels[labels >= 0])

    combined = np.concatenate(all_labels)
    total    = len(combined)
    print(f'\nOverall (labeled only):')
    print(f'  REST    (0): {(combined==0).sum()/total*100:.1f}%')
    print(f'  HIGHWAY (1): {(combined==1).sum()/total*100:.1f}%')
    print(f'  CITY    (2): {(combined==2).sum()/total*100:.1f}%')
    print(f'  Total labeled samples: {total:,}')