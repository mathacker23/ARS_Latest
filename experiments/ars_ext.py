"""Extensions to ARS_V2/ars_eval.py for the revised experiments.

New pieces
  * marginal_decode : forward-backward posterior-marginal decoding (same state space as decode)
  * unigram_na      : unigram baseline that excludes the observed neighbours of each gap
  * bic_mle         : BIC with the unsmoothed (MLE) likelihood, a common conditioning set,
                      and optionally the effective dimension under the no-repeat zeros
  * evaluate_fold_ext : drop-in replacement for evaluate_fold that scores, on identical masks,
                      the joint decoder with and without the no-repeat constraint, the
                      marginal decoder with and without it, and both unigram baselines.
"""
import numpy as np
from ars_eval import MarkovK, decode, make_mask, mask_rng

NEG = -np.inf


def no_repeat_mask(n):
    return ~np.eye(n, dtype=bool)


def _masked_logP(model, trans_mask):
    nk, n = model.n ** model.k, model.n
    logP = model.logP
    if trans_mask is not None:
        last = np.arange(nk) % n
        logP = np.where(trans_mask[last], logP, NEG)
    return logP


def _dom(obs, t, n, allowed):
    m = np.zeros(n, bool)
    if obs[t] >= 0:
        m[obs[t]] = True
    else:
        m[:] = True if allowed is None else allowed
    return m


def _lse(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide='ignore'):
        return np.squeeze(m, axis) + np.log(np.exp(a - m).sum(axis))


def marginal_decode(model, obs, allowed=None, trans_mask=None, return_marginals=False):
    """Posterior marginal modes under the plug-in chain conditioned on the observations
    and the hard constraints. Returns int array (observed positions copied), or None if
    the feasible set is empty."""
    k, n = model.k, model.n
    T, nk, nk1 = len(obs), n ** k, n ** (k - 1)
    logP = _masked_logP(model, trans_mask)
    digits = model.digits
    ok = np.ones(nk, bool)
    for j in range(k):
        ok &= _dom(obs, j, n, allowed)[digits[:, j]]
        if trans_mask is not None and j > 0:
            ok &= trans_mask[digits[:, j - 1], digits[:, j]]
    doms = [None] * k + [_dom(obs, t, n, allowed) for t in range(k, T)]
    steps = T - k
    fw = np.empty((steps + 1, nk))
    fw[0] = np.where(ok, model.logpi, NEG)
    for i in range(steps):
        cand = fw[i][:, None] + np.where(doms[k + i][None, :], logP, NEG)
        fw[i + 1] = _lse(cand.reshape(n, nk1 * n), 0)
    if not np.isfinite(fw[-1]).any():
        return None
    bw = np.zeros((steps + 1, nk))
    for i in range(steps - 1, -1, -1):
        # beta_i(c) = lse_a logP[c,a] + beta_{i+1}((c*n + a) % nk);  (c*n+a)%nk = mid*n + a
        nxt = bw[i + 1].reshape(nk1, n)                       # (mid, a)
        cand = np.where(doms[k + i][None, :], logP, NEG).reshape(n, nk1, n) + nxt[None]
        bw[i] = _lse(cand, 2).reshape(nk)
    post = fw + bw
    post -= _lse(post, 1)[:, None]
    marg = np.empty((T, n))
    first = post[0].reshape((n,) * k)
    for j in range(k):
        ax = tuple(a for a in range(k) if a != j)
        marg[j] = _lse(first, ax) if ax else first
    if steps:
        marg[k:] = _lse(post[1:].reshape(steps, nk1, n), 1)
    out = np.where(obs >= 0, obs, marg.argmax(1))
    return (out, marg) if return_marginals else out


def unigram_na(obs, freq, allowed=None):
    """Most frequent training symbol, excluding the observed neighbours of each gap position."""
    n = len(freq)
    out = obs.copy()
    for t in np.flatnonzero(obs < 0):
        f = freq.astype(float).copy()
        if allowed is not None:
            f[~allowed] = -1
        for s in (t - 1, t + 1):
            if 0 <= s < len(obs) and obs[s] >= 0:
                f[obs[s]] = -1
        out[t] = int(f.argmax())
    return out


def bic_mle(models, train_seqs, effective=False):
    """BIC with MLE likelihood on transitions after the first k_max symbols of each sequence."""
    kmax = max(models)
    out = {}
    for k, m in models.items():
        n = m.n
        w = n ** np.arange(k - 1, -1, -1)
        rows = m.counts.sum(1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            logP = np.where(m.counts > 0, np.log(m.counts / np.maximum(rows, 1)), 0.0)
        ll, L = 0.0, 0
        for s in train_seqs:
            s = np.asarray(s)
            if len(s) <= kmax:
                continue
            ctx = np.lib.stride_tricks.sliding_window_view(s, k) @ w
            ctx = ctx[kmax - k:-1]
            nxt = s[kmax:]
            ll += logP[ctx, nxt].sum()
            L += len(nxt)
        d = n * (n - 1) ** (k - 1) * (n - 2) if effective else n ** k * (n - 1)
        out[k] = -2.0 * ll + d * np.log(max(L, 1))
    return out


def evaluate_fold_ext(train_seqs, test_items, n, cfg, fold, allowed=None, orders=(1, 2, 3),
                      alpha=None, extra=None):
    alpha = cfg['alpha'] if alpha is None else alpha
    models = {k: MarkovK(k, n, alpha).fit(train_seqs) for k in orders}
    nr = no_repeat_mask(n)
    bic_orig = {k: m.bic(train_seqs) for k, m in models.items()}
    bic_fix = bic_mle(models, train_seqs, effective=True)
    freq = np.bincount(np.concatenate(train_seqs), minlength=n).astype(float)
    f_uni = freq.copy()
    if allowed is not None:
        f_uni[~allowed] = -1
    uni = int(f_uni.argmax())
    rows = []
    for it in test_items:
        for w, win in enumerate(it['windows']):
            T = len(win)
            for ri, rate in enumerate(cfg['rates']):
                for ki, kind in enumerate(cfg['mask_kinds']):
                    for rep in range(cfg['masks_per_window']):
                        mask = make_mask(T, rate, kind,
                                         mask_rng(cfg['seed'], fold, it['rec_idx'], w, ri, ki, rep))
                        obs = np.where(mask, -1, win)
                        truth = win[mask]
                        base = dict(rec_id=it['rec_id'], group=it['group'], dataset=it['dataset'],
                                    raga=it['raga'], fold=fold, window=w, rate=rate, mask=kind,
                                    rep=rep, n_missing=int(mask.sum()))
                        if extra:
                            base.update(extra)

                        def add(name, x):
                            acc = np.nan if x is None else float((x[mask] == truth).mean())
                            rows.append(dict(base, model=name, feasible=x is not None, acc=acc))

                        for k, m in models.items():
                            if T <= k:
                                continue
                            add(f'k={k}', decode(m, obs, allowed, None))
                            add(f'k={k} NR', decode(m, obs, allowed, nr))
                            add(f'k={k} MM', marginal_decode(m, obs, allowed, None))
                            add(f'k={k} MM+NR', marginal_decode(m, obs, allowed, nr))
                        rows.append(dict(base, model='unigram', feasible=True,
                                         acc=float((truth == uni).mean())))
                        add('unigram-NA', unigram_na(obs, freq, allowed))
    info = dict(fold=fold, n_train=len(train_seqs),
                k_bic_orig=min(bic_orig, key=bic_orig.get),
                k_bic_fixed=min(bic_fix, key=bic_fix.get),
                **{f'bic_orig_k{k}': bic_orig[k] for k in orders},
                **{f'bic_fixed_k{k}': bic_fix[k] for k in orders},
                **{f'k{k}_contexts_seen': models[k].contexts_seen() for k in orders})
    if extra:
        info.update(extra)
    return rows, info
