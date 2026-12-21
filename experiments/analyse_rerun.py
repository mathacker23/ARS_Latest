"""Summarise the revised experiments: recording-level means, singer-level paired tests,
reproduction check against the original E1/E2 files, and corrected BIC selections."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon

# usage: python analyse_rerun.py OUTDIR E1_hindustani.csv.gz E2_carnatic.csv.gz
out = sys.argv[1]
orig_files = {'hindustani': sys.argv[2], 'carnatic': sys.argv[3]}
d = pd.read_csv(f'{out}/revised_evaluations.csv.gz')
f = pd.read_csv(f'{out}/revised_folds.csv')
per = d.groupby(['tradition', 'mask', 'rate', 'model', 'rec_id', 'group']).acc.mean().reset_index()

# 1. recording-level means
tab = per.groupby(['tradition', 'mask', 'rate', 'model']).acc.mean().unstack('rate').round(3)
pd.set_option('display.width', 200, 'display.max_rows', 200)
print(tab.to_string())
tab.to_csv(f'{out}/summary_means.csv')

# 2. reproduction check
for trad, fn in orig_files.items():
    o = pd.read_csv(fn)
    o = o.groupby(['mask', 'rate', 'model', 'rec_id']).acc.mean().groupby(['mask', 'rate', 'model']).mean()
    n = per[per.tradition == trad].groupby(['mask', 'rate', 'model', 'rec_id']).acc.mean().groupby(['mask', 'rate', 'model']).mean()
    common = o.index.intersection(n.index)
    print(trad, 'reproduction: max |diff| over', len(common), 'cells =', float((o[common] - n[common]).abs().max()))

# 3. singer-level paired comparisons
rng = np.random.default_rng(0)
def singer_ci(diff, groups, B=2000):
    ug = np.unique(groups); idx = {u: np.where(groups == u)[0] for u in ug}
    bs = [diff[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])

comps = [('k=2 NR', 'k=2'), ('k=3 NR', 'k=3'), ('k=2 MM', 'k=2'), ('k=2 MM+NR', 'k=2 NR'),
         ('k=2 MM+NR', 'k=2'), ('unigram-NA', 'unigram'), ('k=2 NR', 'unigram-NA'),
         ('k=2 NR', 'k=1 NR'), ('k=2 NR', 'k=3 NR')]
w = per.pivot_table(index=['tradition', 'mask', 'rate', 'rec_id', 'group'], columns='model', values='acc').reset_index()
rows = []
for (trad, mk, r), sub in w.groupby(['tradition', 'mask', 'rate']):
    for a, b in comps:
        diff = (sub[a] - sub[b]).values
        sg = pd.Series(diff).groupby(sub.group.values).mean()
        p = wilcoxon(sg).pvalue if (sg != 0).any() else 1.0
        lo, hi = singer_ci(diff, sub.group.values)
        rows.append(dict(tradition=trad, mask=mk, rate=r, comp=f'{a} - {b}', diff=diff.mean(),
                         ci=f'[{lo:.3f}, {hi:.3f}]', singers_better=(sg > 0).mean(), p=p))
t = pd.DataFrame(rows)
# Holm within tradition x mask x rate over all comparisons
t['p_holm'] = np.nan
for _, idx in t.groupby(['tradition', 'mask', 'rate']).groups.items():
    ps = t.loc[idx, 'p'].values; o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1, run)
    t.loc[idx, 'p_holm'] = adj
t.to_csv(f'{out}/singer_tests.csv', index=False)
print(t[t['mask'] == 'uniform'].round(4).to_string(index=False))
print(t[(t['mask'] != 'uniform') & t.comp.str.contains('MM')].round(4).to_string(index=False))

# 4. repeats in joint decodes are not stored; feasibility
print('infeasible decodes:', int((~d.feasible).sum()))

# 5. BIC
for trad, g in f.groupby('tradition'):
    print(trad, 'BIC original:', g.k_bic_orig.value_counts().sort_index().to_dict(),
          ' corrected (MLE, common set, d_eff):', g.k_bic_fixed.value_counts().sort_index().to_dict(),
          ' models:', len(g))
