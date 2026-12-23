# ============================================================
# BUAT FIGURE 1-3 LANGSUNG DARI HASIL RUN COLAB (grouped CV)
# Jalankan setelah 01_run_grouped_cv.py selesai (atau pakai results/grouped dari repo ini).
# Menghasilkan: fig1.png, fig2.png, fig3.png (300 dpi)
# ============================================================

import glob, json, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HASIL_DIR = os.environ.get('HAM_OUT', 'results/grouped')
csv_path = glob.glob(os.path.join(HASIL_DIR, 'cv_results_grouped.csv'))
assert csv_path, 'cv_results_grouped.csv tidak ditemukan di ' + HASIL_DIR
HASIL = os.path.dirname(csv_path[0]); print('Folder hasil:', HASIL)
OUT = 'results/figures'; os.makedirs(OUT, exist_ok=True)

ORDER = ['Baseline','Class Weighting','Random Oversampling','Random Undersampling','SMOTE',
         'Borderline-SMOTE','ADASYN','SMOTE-Tomek','SMOTE-ENN']
SHORT = {'Random Oversampling':'ROS','Random Undersampling':'RUS'}
C = ['akiec','bcc','bkl','df','nv','vasc','mel']   # urutan kode label 0..6

df = pd.read_csv(csv_path[0])
print('Jumlah baris:', len(df), '(harus 90 = 9 skenario x 10 fold)')
mean = df.groupby('scenario').mean(numeric_only=True).loc[ORDER]
sd   = df.groupby('scenario').std(numeric_only=True).loc[ORDER]   # SD antar 10 fold (ddof=1)
LAB  = [SHORT.get(s, s) for s in ORDER]
LAB2 = [l.replace('Borderline-SMOTE','Borderline-\nSMOTE').replace('Class Weighting','Class\nWeighting')
         .replace('SMOTE-Tomek','SMOTE-\nTomek').replace('SMOTE-ENN','SMOTE-\nENN') for l in LAB]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8})

# ---------------- FIGURE 2: Macro F1 (a) dan recall melanoma (b) ----------------
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), dpi=300)
col = ['#9aa5b1'] + ['#3b6ea5']*8
for a, (c, t, ttl) in zip(ax, [('f1_macro','Macro F1-Score','(a) Macro F1-Score'),
                               ('recall_mel','Recall of melanoma (mel)','(b) Melanoma recall')]):
    m = mean[c].values; e = sd[c].values
    a.bar(range(9), m, yerr=e, color=col, capsize=2, error_kw=dict(lw=.7))
    a.set_xticks(range(9)); a.set_xticklabels(LAB2, rotation=60, ha='right', fontsize=6)
    a.set_ylabel(t, fontsize=7); a.set_title(ttl, fontsize=8, loc='left')
    a.grid(axis='y', lw=.3, alpha=.6); a.set_axisbelow(True)
    for i, v in enumerate(m): a.text(i, v+e[i]+0.01, f'{v:.3f}', ha='center', fontsize=5.5)
    a.set_ylim(0, (m+e).max()*1.18)
    for s in ('top','right'): a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(f'{OUT}/fig2.png'); plt.close()

# ---------------- FIGURE 3: confusion matrix Baseline vs ADASYN ----------------
# repeat 1 = fold00..fold04 (tiap citra tepat satu kali jadi data uji)
files = sorted(glob.glob(f'{HASIL}/fold0[0-4].json'))
assert len(files) == 5, f'butuh fold00-04.json di {HASIL}, ketemu {len(files)}'
cms = {}
for f in files:
    d = json.load(open(f))
    for k, v in d['cms'].items(): cms[k] = cms.get(k, 0) + np.array(v)
print('Total citra uji repeat 1:', int(cms['Baseline'].sum()), '(harus 10015)')

fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.3), dpi=300)
for a, k, ttl in zip(ax, ['Baseline','ADASYN'], ['(a) Baseline','(b) ADASYN']):
    M = cms[k]; R = M/M.sum(1, keepdims=True)
    a.imshow(R, cmap='Blues', vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            a.text(j, i, f'{M[i,j]}\n{R[i,j]*100:.0f}%', ha='center', va='center', fontsize=4.8,
                   color='white' if R[i,j] > .55 else 'black')
    a.set_xticks(range(7)); a.set_yticks(range(7))
    a.set_xticklabels(C, fontsize=6, rotation=45, ha='right'); a.set_yticklabels(C, fontsize=6)
    a.set_xlabel('Predicted', fontsize=7); a.set_ylabel('True', fontsize=7); a.set_title(ttl, fontsize=8, loc='left')
    i = C.index('mel'); a.add_patch(plt.Rectangle((-.5, i-.5), 7, 1, fill=False, ec='#c0392b', lw=1))
plt.tight_layout(); plt.savefig(f'{OUT}/fig3.png'); plt.close()

# ---------------- FIGURE 1: flowchart ----------------
fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=300); ax.set_xlim(0,100); ax.set_ylim(0,52); ax.axis('off')
def box(x,y,w,h,t,fc='#eef3f8',ec='#34495e',fs=5.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=1',fc=fc,ec=ec,lw=.8))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.25)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,lw=.8,color='#34495e'))
box(1,38,22,11,'HAM10000 pixel data\n(hmnist_28_28_RGB.csv)\n10,015 images\n2,352 features')
box(27,38,22,11,'Metadata\n(HAM10000_metadata.csv)\nlesion_id\n7,470 unique lesions')
box(53,38,22,11,'Stratified grouped\n5-fold CV, 2 repeats\n(seeds 42 and 43)\n= 10 folds')
box(79,38,20,11,'Split of each fold:\ntraining part\nand test part')
for x in (23.3,49.3,75.3): arr(x,43.5,x+3.4,43.5)
arr(89,37.6,89,30.2)
ax.add_patch(plt.Rectangle((1,3),98,27,fill=False,ec='#7f8c8d',ls='--',lw=.8))
ax.text(2.2,27.2,'Repeated for each of the 10 folds (no lesion appears in both parts)',fontsize=5.6,style='italic',color='#555',va='center')
box(3,7,19,15,'Training part\n(about 8,000 images)\n\nImbalance handling\napplied here only',fc='#fdf2e0',ec='#b9770e')
box(25.5,7,21.5,15,'9 scenarios\nBaseline, Class Weighting,\nROS, RUS, SMOTE,\nBorderline-SMOTE, ADASYN,\nSMOTE-Tomek, SMOTE-ENN',fc='#fdf2e0',ec='#b9770e',fs=4.7)
box(51,7,15,15,'LightGBM\nsame settings\nfor all\nscenarios')
box(70,7,13,15,'Predict\ntest part\n(original class\ndistribution)')
box(87,7,11,15,'Metrics\nand\npaired\ntests',fc='#e8f5e9',ec='#2e7d32')
for a_, b_ in ((22.3,25.2),(47.3,50.7),(66.3,69.7),(83.3,86.7)): arr(a_,14.5,b_,14.5)
plt.savefig(f'{OUT}/fig1.png', bbox_inches='tight', pad_inches=0.05); plt.close()

print('Gambar tersimpan di', OUT)
