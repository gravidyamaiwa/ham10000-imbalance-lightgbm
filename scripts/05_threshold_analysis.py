import json,glob,os,sys,numpy as np,pandas as pd
# pemakaian: python 05_threshold_analysis.py results/grouped   (folder berisi fold00..09.json)
FD=sys.argv[1] if len(sys.argv)>1 else 'results/grouped'
from sklearn.metrics import roc_auc_score
SC=['Baseline','Class Weighting','SMOTE','ADASYN','SMOTE-ENN']
TH=[0.05,0.10,0.15,0.20,0.30,0.40,0.50]
rows=[];auc=[]
for f in sorted(glob.glob(os.path.join(FD,'fold0*.json'))):
    d=json.load(open(f)); y=np.array(d['y_test'])==6
    for s in SC:
        P=np.array(d['probs'][s]); p=P[:,6]
        auc.append(dict(s=s,auc=roc_auc_score(y,p)))
        for t in TH:
            pred=p>=t; tp=(pred&y).sum(); fp=(pred&~y).sum(); fn=(~pred&y).sum(); tn=(~pred&~y).sum()
            rows.append(dict(s=s,t=t,recall=tp/(tp+fn),spec=tn/(tn+fp),prec=tp/(tp+fp) if tp+fp else np.nan,
                             fp_per_tp=fp/tp if tp else np.nan,flag=pred.mean()))
R=pd.DataFrame(rows); A=pd.DataFrame(auc)
m=R.groupby(['s','t']).mean().round(3)
print(m.to_string()); 
a=A.groupby('s').agg(['mean','std']).round(3); print(a)
# threshold needed for recall>=0.8 / 0.9 (per fold, then mean spec)
out=[]
for f in sorted(glob.glob(os.path.join(FD,'fold0*.json'))):
    d=json.load(open(f)); y=np.array(d['y_test'])==6
    for s in SC:
        p=np.array(d['probs'][s])[:,6]
        for target in (0.8,0.9):
            ts=np.sort(np.unique(p))[::-1]
            best=None
            for t in np.linspace(0.001,0.99,990)[::-1]:
                pred=p>=t
                if (pred&y).sum()/y.sum()>=target: best=t;break
            pred=p>=best; tn=(~pred&~y).sum(); fp=(pred&~y).sum()
            out.append(dict(s=s,target=target,thr=best,spec=tn/(tn+fp),prec=(pred&y).sum()/pred.sum(),flag=pred.mean()))
O=pd.DataFrame(out).groupby(['s','target']).mean().round(3); print(O.to_string())
os.makedirs('results/analysis',exist_ok=True); m.to_csv(os.path.join('results/analysis','threshold_mel.csv')); O.to_csv(os.path.join('results/analysis','threshold_target_recall.csv')); a.to_csv(os.path.join('results/analysis','auc_mel.csv'))
