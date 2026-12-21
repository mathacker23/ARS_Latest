"""Singer-clustered bootstrap intervals and singer-level Holm-Wilcoxon tests.
usage: python clustered.py RESULTS.csv.gz [OUTPUT_PREFIX]
"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
d=pd.read_csv(sys.argv[1])
prefix=sys.argv[2] if len(sys.argv)>2 else os.path.splitext(os.path.splitext(sys.argv[1])[0])[0]
rng=np.random.default_rng(0); B=2000
per=d.groupby(['mask','rate','model','rec_id','group']).acc.mean().reset_index()
def boot(vals_by_rec, groups, cluster):
    vals=np.asarray(vals_by_rec); g=np.asarray(groups)
    if cluster:
        ug=np.unique(g); idx={u:np.where(g==u)[0] for u in ug}
        out=[]
        for _ in range(B):
            s=rng.choice(ug,len(ug)); ii=np.concatenate([idx[u] for u in s]); out.append(vals[ii].mean())
    else:
        out=[vals[rng.integers(0,len(vals),len(vals))].mean() for _ in range(B)]
    return np.percentile(out,[2.5,97.5])
rows=[]
for (mk,r,m),sub in per.groupby(['mask','rate','model']):
    if m not in ('k=1','k=2','k=3'): continue
    lo,hi=boot(sub.acc,sub.group,False); clo,chi=boot(sub.acc,sub.group,True)
    rows.append(dict(mask=mk,rate=r,model=m,acc=sub.acc.mean(),rec_ci=f'[{lo:.3f}, {hi:.3f}]',singer_ci=f'[{clo:.3f}, {chi:.3f}]',rec_w=hi-lo,sing_w=chi-clo))
ci=pd.DataFrame(rows); ci.to_csv(prefix+'_ci.csv',index=False)
print(ci[ci['mask']=='uniform'].round(3).to_string(index=False))
print('median width ratio singer/recording:', round((ci.sing_w/ci.rec_w).median(),2))
# paired comparisons at singer level
w=per.pivot_table(index=['mask','rate','rec_id','group'],columns='model',values='acc').reset_index()
out=[]
for (mk,r),sub in w.groupby(['mask','rate']):
    block=[]
    for a,b in [('k=2','k=1'),('k=2','k=3'),('k=2','unigram')]:
        sub=sub.assign(diff=sub[a]-sub[b])
        sg=sub.groupby('group')['diff'].mean()
        p=wilcoxon(sg).pvalue
        lo,hi=boot(sub['diff'].values,sub.group.values,True)
        block.append(dict(mask=mk,rate=r,comp=f'{a} vs {b}',diff=round(sub['diff'].mean(),3),singer_ci=f'[{lo:.3f}, {hi:.3f}]',singers=len(sg),share_singers_better=round((sg>0).mean(),2),p=p))
    ps=np.array([x['p'] for x in block]); o=np.argsort(ps); adj=np.empty(3); run=0
    for i,j in enumerate(o): run=max(run,(3-i)*ps[j]); adj[j]=min(1,run)
    for x,a_ in zip(block,adj): x['p_holm']=a_
    out+=block
t=pd.DataFrame(out); t.to_csv(prefix+'_tests_singer.csv',index=False)
pd.set_option('display.width',200)
print(t.to_string(index=False))
