"""validate_predictions.py - check a predictions CSV against the shared data (Member A)."""
import glob
import numpy as np
import pandas as pd

COLS = ['subject_id', 'epoch_idx', 'y_true', 'y_pred']


def validate(path, data_dir='data/processed'):
    df = pd.read_csv(path)
    errors = []
    if not set(COLS) <= set(df.columns):
        return ['missing columns: ' + str(sorted(set(COLS) - set(df.columns)))]
    if not df['y_pred'].isin([0, 1, 2, 3, 4]).all():
        errors.append('y_pred has values outside 0-4')
    if df[['subject_id', 'epoch_idx']].duplicated().any():
        errors.append('duplicate (subject_id, epoch_idx) rows')
    for p in sorted(glob.glob(data_dir + '/*.npz')):
        z = np.load(p, allow_pickle=False)
        sid = str(z['subject_id'])
        sub = df[df['subject_id'] == sid].sort_values('epoch_idx')
        if len(sub) != len(z['labels']):
            errors.append(f'{sid}: {len(sub)} rows, expected {len(z["labels"])}')
            continue
        if not (sub['epoch_idx'].values == np.arange(len(sub))).all():
            errors.append(f'{sid}: epoch_idx must be 0..n-1')
        if not (sub['y_true'].values == z['labels']).all():
            errors.append(f'{sid}: y_true differs from Expert 1 labels')
    return errors


if __name__ == '__main__':
    import sys
    errs = validate(sys.argv[1])
    print('VALID' if not errs else '\n'.join(errs))
