"""make_splits.py - subject-wise 5-fold split, seed 42, stratified by group (Member A)."""
import numpy as np
import pandas as pd

SEED = 42
N_FOLDS = 5
IN_CSV = 'data/processed/subjects.csv'
OUT_CSV = 'data/processed/splits.csv'


def make_splits():
    df = pd.read_csv(IN_CSV)
    rng = np.random.RandomState(SEED)
    rows = []
    offset = 0
    for g in sorted(df['group'].unique()):
        ids = sorted(df.loc[df['group'] == g, 'subject_id'])
        order = rng.permutation(len(ids))
        for rank, i in enumerate(order):
            rows.append({'subject_id': ids[i],
                         'group': g,
                         'fold': (rank + offset) % N_FOLDS})
        offset += len(ids)
    sp = pd.DataFrame(rows).sort_values('subject_id').reset_index(drop=True)
    sp.to_csv(OUT_CSV, index=False)
    return sp


if __name__ == '__main__':
    print(make_splits())
