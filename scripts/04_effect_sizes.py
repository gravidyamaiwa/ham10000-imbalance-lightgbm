# Cohen's d_z (paired) + Hedges' g_z untuk perbandingan berpasangan antar-fold.
# Pakai: python efek_ukuran.py cv_results_grouped.csv   (di Colab: ganti path CSV)
import sys, numpy as np, pandas as pd
path = sys.argv[1] if len(sys.argv) > 1 else 'cv_results_grouped.csv'
df = pd.read_csv(path)
ORDER = ['Baseline','Class Weighting','Random Oversampling','Random Undersampling','SMOTE',
         'Borderline-SMOTE','ADASYN','SMOTE-Tomek','SMOTE-ENN']
SHORT = {'Random Oversampling':'ROS','Random Undersampling':'RUS'}
def dz(col, a, b):
    M = df.pivot(index='fold', columns='scenario', values=col); d = M[a] - M[b]
    n = len(d); s = d.std(ddof=1)
    z = d.mean()/s if s > 0 else np.nan
    return z, z*(1 - 3/(4*(n-1)-1))          # Hedges' correction (df = n-1)
rows = []
for col in ('f1_macro', 'balanced_acc'):
    pairs = [(o, 'Baseline') for o in ORDER[1:]] + [('ADASYN', o) for o in ORDER if o not in ('ADASYN','Baseline')]
    for a, b in pairs:
        z, g = dz(col, a, b)
        rows.append(dict(metrik=col, perbandingan=f"{SHORT.get(a,a)} - {SHORT.get(b,b)}", d_z=round(z,2), g_z=round(g,2)))
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv('efek_ukuran.csv', index=False)
