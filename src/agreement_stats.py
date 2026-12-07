"""agreement_stats.py - sleep-metric agreement: predicted vs Expert 1 (Member A)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import sleep_metrics

METRICS = ['TRT', 'TST', 'SE', 'SL', 'WASO', 'N1_min', 'N2_min', 'N3_min', 'REM_min']
PLOT_METRICS = ['TRT', 'TST', 'SE', 'SL', 'N1_min', 'N2_min', 'N3_min', 'REM_min']
ALPHA = 0.01
COLORS = {'healthy': '#1f77b4', 'patient': '#d62728'}


def predicted_metrics(pred_df):
    rows = {}
    for sid, g in pred_df.groupby('subject_id'):
        rows[sid] = sleep_metrics.metrics_from_labels(
            g.sort_values('epoch_idx')['y_pred'].values)
    return pd.DataFrame(rows).T.astype(float)


def agreement_table(ref, pred, groups):
    out = []
    for grp in ['healthy', 'patient', 'all']:
        ids = [s for s in ref.index if grp == 'all' or groups[s] == grp]
        for m in METRICS:
            a = ref.loc[ids, m].astype(float).values
            b = pred.loc[ids, m].astype(float).values
            if np.std(a) == 0 or np.std(b) == 0:
                r, p = (1.0, 0.0) if np.allclose(a, b) else (np.nan, np.nan)
            else:
                r, p = stats.pearsonr(a, b)
            d = a - b
            sd = d.std(ddof=1)
            out.append({'group': grp, 'metric': m, 'n': len(ids),
                        'pearson_r': r, 'p_value': p,
                        'significant_0.01': bool(p < ALPHA) if p == p else False,
                        'bias_expert_minus_pred': d.mean(),
                        'loa_low': d.mean() - 1.96 * sd,
                        'loa_high': d.mean() + 1.96 * sd,
                        'MAE': np.abs(d).mean(),
                        'RMSE': np.sqrt((d ** 2).mean())})
    return pd.DataFrame(out)


def bland_altman_plot(ref, pred, groups, path, title):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, m in zip(axes.ravel(), PLOT_METRICS):
        a = ref[m].astype(float)
        b = pred.loc[ref.index, m].astype(float)
        mean, diff = (a + b) / 2, a - b
        for grp, c in COLORS.items():
            idx = [s for s in ref.index if groups[s] == grp]
            ax.scatter(mean[idx], diff[idx], s=28, c=c, label=grp, alpha=0.8)
        bias, sd = diff.mean(), diff.std(ddof=1)
        ax.axhline(bias, color='gray', ls='--')
        ax.axhline(bias + 1.96 * sd, color='red', ls='--')
        ax.axhline(bias - 1.96 * sd, color='red', ls='--')
        ax.set_title(f'{m}  (bias {bias:.1f}, LoA {bias - 1.96 * sd:.1f} to {bias + 1.96 * sd:.1f})',
                     fontsize=10)
        ax.set_xlabel('mean of expert and predicted')
        ax.set_ylabel('expert - predicted')
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(pred_path, ref_path='results/reference_metrics.csv', out_dir='results', tag=None):
    tag = tag or os.path.splitext(os.path.basename(pred_path))[0]
    ref = pd.read_csv(ref_path).set_index('subject_id')
    groups = ref['group'].to_dict()
    pred = predicted_metrics(pd.read_csv(pred_path))
    pred = pred.loc[ref.index]
    pred.to_csv(f'{out_dir}/predicted_metrics_{tag}.csv')
    tab = agreement_table(ref, pred, groups)
    tab.to_csv(f'{out_dir}/agreement_{tag}.csv', index=False)
    bland_altman_plot(ref, pred, groups, f'{out_dir}/bland_altman_{tag}.png',
                      f'Bland-Altman: {tag}')
    return tab


if __name__ == '__main__':
    import sys
    print(run(sys.argv[1]).round(3).to_string())
