import pandas as pd, numpy as np
from scipy import stats
import sys
# pemakaian: python analisis_statistik.py cv_results_fast.csv   (atau cv_results_grouped.csv)
df=pd.read_csv(sys.argv[1])
order=['Baseline','Class Weighting','Random Oversampling','Random Undersampling','SMOTE','Borderline-SMOTE','ADASYN','SMOTE-Tomek','SMOTE-ENN']
P=df.pivot(index='fold',columns='scenario',values='f1_macro')
B=df.pivot(index='fold',columns='scenario',values='balanced_acc')
K=10; ntr=int(df.groupby('scenario').n_train.mean().get('Baseline')); nte=int(round(10015-ntr))
def holm(p):
    idx=np.argsort(p); m=len(p); adj=np.empty(m); cur=0
    for i,j in enumerate(idx):
        cur=max(cur,(m-i)*p[j]); adj[j]=min(1,cur)
    return adj
def comp(M,a,b):
    d=M[a]-M[b]; w=stats.wilcoxon(M[a],M[b]).pvalue
    t=d.mean()/np.sqrt((1/K+nte/ntr)*d.var(ddof=1)); pnb=2*stats.t.sf(abs(t),K-1)
    rng=np.random.default_rng(0); bs=[rng.choice(d.values,K).mean() for _ in range(10000)]
    se=np.sqrt((1/K+nte/ntr)*d.var(ddof=1)); tc=stats.t.ppf(.975,K-1)
    return dict(pair=f'{a} - {b}',diff=d.mean(),ci_nb_lo=d.mean()-tc*se,ci_nb_hi=d.mean()+tc*se,dz=d.mean()/d.std(ddof=1),wins=int((d>0).sum()),p_w=w,p_nb=pnb)
def table(M,pairs,name):
    r=pd.DataFrame([comp(M,a,b) for a,b in pairs])
    r['p_w_holm']=holm(r.p_w.values); r['p_nb_holm']=holm(r.p_nb.values)
    print('\n==',name); print(r.round(4).to_string(index=False))
for M,n in [(P,'F1-macro'),(B,'Balanced acc')]:
    table(M,[(o,'Baseline') for o in order[1:]],n+': metode - Baseline (Holm m=8)')
    table(M,[('ADASYN',o) for o in order if o!='ADASYN'],n+': ADASYN - lainnya (Holm m=8)')
cols=['accuracy','balanced_acc','f1_macro']+[f'f1_{c}' for c in ['akiec','bcc','bkl','df','nv','vasc','mel']]
g=df.groupby('scenario')[cols]
out=(g.mean().round(3).astype(str)+' ± '+g.std().round(3).astype(str)).loc[order]
print(out.to_string())
out.to_csv('tabel_7kelas_mean_sd.csv')
