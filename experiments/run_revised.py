"""Run the revised experiments on a symbol corpus.

usage: python run_revised.py CORPUS.csv OUTDIR [--seq-col seq] [--jobs 2]

CORPUS.csv needs one row per recording with columns
  rec_id, group (singer), dataset, raga, tradition (hindustani/carnatic), and a column of
  space-separated 12-svara symbols (default name 'seq'), alphabet S r R g G m M P d D n N.
Protocol as in the paper: one model per raga label (>=3 recordings, >=2 singers),
GroupKFold by singer with min(5, singers) folds, windows of 32, three masks, 4 reps, alpha=0.5.
"""
import sys, argparse, os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupKFold
from ars_eval import encode, windows
from ars_ext import evaluate_fold_ext

SVARA12 = ['S', 'r', 'R', 'g', 'G', 'm', 'M', 'P', 'd', 'D', 'n', 'N']
CFG = dict(alpha=0.5, rates=[0.1, 0.3, 0.5], mask_kinds=['uniform', 'contiguous', 'burst'],
           masks_per_window=4, seed=20260731, n_folds=5, win_len=32, max_windows=5, min_eval_len=15,
           min_events=10)


def raga_job(args):
    tradition, raga, sub, seq_col, fmap = args
    sub = sub.reset_index(drop=True)
    seqs = [encode(s, SVARA12) for s in sub[seq_col]]
    keep = [i for i, s in enumerate(seqs) if len(s) >= CFG['min_events']]
    sub, seqs = sub.iloc[keep].reset_index(drop=True), [seqs[i] for i in keep]
    groups = sub['group'].astype(str).values
    if len(sub) < 3 or len(set(groups)) < 2:
        return [], []
    rows, infos = [], []
    if fmap is not None:   # reproduce a previous run's singer-to-fold assignment exactly
        fold_of = np.array([fmap[g] for g in groups])
        splits = [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in sorted(set(fold_of))]
    else:
        splits = GroupKFold(n_splits=min(CFG['n_folds'], len(set(groups)))).split(sub, groups=groups)
    for fold, (tr, te) in enumerate(splits):
        items = []
        for i in te:
            w = windows(seqs[i], CFG['win_len'], CFG['max_windows'], CFG['min_eval_len'])
            if w:
                items.append(dict(rec_id=sub.rec_id[i], rec_idx=i, group=groups[i],
                                  dataset=sub.dataset[i], raga=raga, windows=w))
        r, info = evaluate_fold_ext([seqs[i] for i in tr], items, 12, CFG, fold,
                                    extra=dict(tradition=tradition, raga_model=raga))
        rows += r
        infos.append(info)
    return rows, infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('corpus'); ap.add_argument('outdir')
    ap.add_argument('--seq-col', default='seq'); ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--fold-map', help='CSV with tradition, raga_model, group, fold')
    ap.add_argument('--only', help='file listing tradition<TAB>raga pairs to run')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    df = pd.read_csv(a.corpus)
    fm = None
    if a.fold_map:
        m = pd.read_csv(a.fold_map)
        fm = {k: dict(zip(g.group.astype(str), g.fold)) for k, g in m.groupby(['tradition', 'raga_model'])}
    only = None
    if a.only:
        only = {tuple(l.rstrip('\n').split('\t')) for l in open(a.only) if l.strip()}
    jobs = [(t, r, sub, a.seq_col, None if fm is None else fm.get((t, r)))
            for (t, r), sub in df.groupby(['tradition', 'raga'])
            if only is None or (t, r) in only]
    jobs.sort(key=lambda j: -len(j[2]))
    rows, infos = [], []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r, i in ex.map(raga_job, jobs):
            rows += r; infos += i
    pd.DataFrame(rows).to_csv(f'{a.outdir}/revised_evaluations.csv.gz', index=False)
    pd.DataFrame(infos).to_csv(f'{a.outdir}/revised_folds.csv', index=False)
    print('done:', len(rows), 'evaluations,', len(infos), 'raga-fold models')


if __name__ == '__main__':
    main()
