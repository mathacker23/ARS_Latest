import itertools, numpy as np
from scipy.special import logsumexp
from ars_eval import MarkovK, decode, brute_force
from ars_ext import marginal_decode, no_repeat_mask, unigram_na, bic_mle
rng=np.random.default_rng(1)
def collapse(s): return np.array([s[0]]+[b for a,b in zip(s,s[1:]) if b!=a])
bad=0; cases=0
for trial in range(300):
    n=int(rng.integers(3,6)); k=int(rng.integers(1,4)); T=int(rng.integers(k+2,8))
    seqs=[collapse(rng.integers(0,n,int(rng.integers(20,60)))) for _ in range(5)]
    m=MarkovK(k,n,alpha=float(rng.choice([0.1,0.5,2]))).fit(seqs)
    truth=collapse(rng.integers(0,n,40))[:T]
    if len(truth)<T: continue
    obs=truth.copy(); obs[rng.random(T)<0.5]=-1
    allowed=None if rng.random()<0.6 else (rng.random(n)<0.7)
    if allowed is not None: allowed[0]=True
    for tm in (None, no_repeat_mask(n)):
        cases+=1
        # joint: DP vs brute force
        x=decode(m,obs,allowed,tm); xb,sb=brute_force(m,obs,allowed,tm)
        if (x is None)!=(xb is None) or (x is not None and abs(m.score(x)-sb)>1e-9): bad+=1; print('viterbi mismatch')
        # marginals vs enumeration
        doms=[[obs[t]] if obs[t]>=0 else [a for a in range(n) if allowed is None or allowed[a]] for t in range(T)]
        xs=[np.array(x_) for x_ in itertools.product(*doms) if tm is None or all(tm[x_[i],x_[i+1]] for i in range(T-1))]
        r=marginal_decode(m,obs,allowed,tm,return_marginals=True)
        if not xs:
            if r is not None: bad+=1; print('feasibility mismatch')
            continue
        sc=np.array([m.score(x_) for x_ in xs]); lz=logsumexp(sc)
        M=np.zeros((T,n))
        for x_,s_ in zip(xs,sc): M[np.arange(T),x_]+=np.exp(s_-lz)
        out,lm=r
        if not np.allclose(np.exp(lm),M,atol=1e-8): bad+=1; print('marginal mismatch',n,k,T)
print('cases',cases,'mismatches',bad)
# NR property: decoded sequences never repeat
m=MarkovK(3,12,0.5).fit([collapse(rng.integers(0,12,200)) for _ in range(3)])
obs=collapse(rng.integers(0,12,80))[:32].copy(); obs[5:21]=-1
for f in (decode, marginal_decode):
    x=f(m,obs,None,no_repeat_mask(12)); print(f.__name__,'repeats with NR:',int((x[1:]==x[:-1]).sum()), ' without:', int((f(m,obs,None,None)[1:]==f(m,obs,None,None)[:-1]).sum()))
print('unigram_na', unigram_na(np.array([2,-1,0,-1,-1,1]), np.array([5,1,9,3.])))
