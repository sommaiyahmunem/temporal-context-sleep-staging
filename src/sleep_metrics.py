"""sleep_metrics.py - sleep metrics from a hypnogram (Member A)."""
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

EPOCH_MIN = 0.5
STAGES = ['W', 'N1', 'N2', 'N3', 'REM']


def metrics_from_labels(labels):
    """labels: 1-D int array, 0=W 1=N1 2=N2 3=N3 4=REM, one entry per 30 s epoch."""
    y = np.asarray(labels)
    n = y.size
    trt = n * EPOCH_MIN
    sleep = y != 0
    tst = sleep.sum() * EPOCH_MIN
    if sleep.any():
        onset = int(np.argmax(sleep))
        sl = onset * EPOCH_MIN
        waso = (y[onset:] == 0).sum() * EPOCH_MIN
        rem_idx = np.where(y == 4)[0]
        rem_lat = (rem_idx[0] - onset) * EPOCH_MIN if rem_idx.size else np.nan
    else:
        sl, waso, rem_lat = trt, 0.0, np.nan
    row = {'TRT': trt, 'TST': tst, 'SE': 100.0 * tst / trt,
           'SL': sl, 'WASO': waso, 'REM_latency': rem_lat}
    for k, nm in enumerate(STAGES):
        row[nm + '_min'] = (y == k).sum() * EPOCH_MIN
    return row


def build_reference(in_dir='data/processed', out_dir='results'):
    rows1, rows2, kap = [], [], []
    for p in sorted(glob.glob(in_dir + '/*.npz')):
        z = np.load(p, allow_pickle=False)
        sid, grp = str(z['subject_id']), str(z['group'])
        y1 = z['labels']
        y2 = z['labels_expert2']
        rows1.append({'subject_id': sid, 'group': grp, **metrics_from_labels(y1)})
        if (y2 >= 0).all():
            rows2.append({'subject_id': sid, 'group': grp, **metrics_from_labels(y2)})
            kap.append({'subject_id': sid, 'group': grp,
                        'kappa_expert1_vs_expert2': cohen_kappa_score(y1, y2),
                        'agreement': float((y1 == y2).mean())})
    d1 = pd.DataFrame(rows1)
    d2 = pd.DataFrame(rows2)
    dk = pd.DataFrame(kap)
    d1.to_csv(out_dir + '/reference_metrics.csv', index=False)
    d2.to_csv(out_dir + '/reference_metrics_expert2.csv', index=False)
    dk.to_csv(out_dir + '/interscorer_kappa.csv', index=False)
    return d1, d2, dk
