"""build_dataset.py - process subjects and write subjects.csv (Member A)."""
import os
import glob
import gc
import numpy as np
import pandas as pd
import load_isruc
import preprocess

OUT_DIR = 'data/processed'
CLASSES = ['W', 'N1', 'N2', 'N3', 'REM']


def process(cohort, numbers, overwrite=False):
    for num in numbers:
        sid = load_isruc.subject_id(cohort, num)
        path = os.path.join(OUT_DIR, sid + '.npz')
        if os.path.exists(path) and not overwrite:
            print(sid, 'exists, skipping')
            continue
        try:
            d = load_isruc.load_subject(cohort, num)
            out = preprocess.preprocess_subject(d)
            preprocess.save_subject(out, OUT_DIR)
            print(sid, 'done:', out['epochs'].shape)
        except Exception as e:
            print(sid, 'FAILED:', repr(e))
        finally:
            tmp = os.path.join(load_isruc.TMP_DIR, sid + '.edf')
            if os.path.exists(tmp):
                os.remove(tmp)
            gc.collect()


def write_subjects_csv():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT_DIR, '*.npz'))):
        z = np.load(p, allow_pickle=False)
        lab = z['labels']
        counts = np.bincount(lab, minlength=5)
        row = {
            'subject_id': str(z['subject_id']),
            'group': str(z['group']),
            'n_epochs': int(lab.size),
            'minutes': lab.size * 0.5,
            'n_clipped': int(z['clipped'].sum()),
            'size_mb': round(os.path.getsize(p) / 1e6, 1),
        }
        for k, nm in enumerate(CLASSES):
            row['n_' + nm] = int(counts[k])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, 'subjects.csv'), index=False)
    return df
