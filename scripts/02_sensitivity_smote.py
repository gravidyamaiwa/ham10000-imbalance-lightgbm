# =====================================================================
# UJI SENSITIVITAS SMOTE (jawaban Reviewer C no. 3): k_neighbors & sampling_strategy
# + pemeriksaan visual citra sintetis.  Jalankan di Colab, SATU FILE = BEBERAPA SEL (# %%).
# Fold IDENTIK dengan eksperimen utama (StratifiedGroupKFold, seed 42 & 43, group = lesion_id),
# model & PARAMS sama persis -> hasil bisa dibandingkan berpasangan dgn SMOTE (k=5, 'auto').
# =====================================================================

# %% [1] Setup  (jika perlu: !pip -q install imbalanced-learn==0.14.2 lightgbm==4.6.0 scikit-learn==1.6.1)
import os, json, time, glob
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from imblearn.over_sampling import SMOTE
import lightgbm as lgb

DIR = os.environ.get("HAM_DIR", "data")
OUT = os.environ.get("HAM_OUT_SENS", "results/sensitivity"); os.makedirs(OUT, exist_ok=True)
MAIN = os.environ.get("HAM_OUT", "results/grouped")   # hasil eksperimen utama (cv_results_grouped.csv)
SEEDS, N_SPLITS = [42, 43], 5
PARAMS = dict(objective="multiclass", num_class=7, n_estimators=150, max_depth=6, learning_rate=0.1,
              colsample_bytree=0.3, max_bin=63, random_state=42, n_jobs=-1, verbose=-1)
CLASSES = ["akiec","bcc","bkl","df","nv","vasc","mel"]

# Varian yang diuji (SMOTE saja). Hapus baris untuk menghemat waktu (~35 menit per varian, 10 fold).
#   ("nama", k_neighbors, rasio)   rasio=None -> 'auto' (setiap kelas minoritas dinaikkan ke jumlah kelas mayoritas)
#   rasio=r -> setiap kelas minoritas dinaikkan ke r x jumlah kelas mayoritas (kelas yang sudah >= itu tidak diubah)
VARIAN = [
    ("SMOTE k=3",           3,  None),
    ("SMOTE k=10",          10, None),
    ("SMOTE ratio 0.25",    5,  0.25),
    ("SMOTE ratio 0.50",    5,  0.50),
]

px   = pd.read_csv(os.path.join(DIR, "hmnist_28_28_RGB.csv"))
meta = pd.read_csv(os.path.join(DIR, "HAM10000_metadata.csv"))
y = px["label"].values; X = px.drop(columns=["label"]).astype("float32").values
lesion = meta["lesion_id"].values
assert (meta["dx"].map({c:i for i,c in enumerate(CLASSES)}).values == y).all()

def strategi(ytr, rasio):
    if rasio is None: return "auto"
    cnt = np.bincount(ytr, minlength=7); target = int(rasio * cnt.max())
    return {c: max(int(cnt[c]), target) for c in range(7) if c != cnt.argmax()}

# %% [2] Loop (checkpoint per fold & varian; aman bila Colab putus -> jalankan ulang sel ini)
fold_id = 0
for seed in SEEDS:
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups=lesion):
        for nama, k, rasio in VARIAN:
            ck = os.path.join(OUT, f"{nama.replace(' ','_').replace('=','')}_fold{fold_id:02d}.json")
            if os.path.exists(ck): continue
            assert len(set(lesion[tr]) & set(lesion[te])) == 0
            t0 = time.time()
            Xr, yr = SMOTE(k_neighbors=k, sampling_strategy=strategi(y[tr], rasio),
                           random_state=42).fit_resample(X[tr], y[tr])
            t_res = time.time() - t0; t1 = time.time()
            m = lgb.LGBMClassifier(**PARAMS).fit(Xr, yr); t_fit = time.time() - t1
            yp = m.predict(X[te])
            rec = dict(scenario=nama, fold=fold_id, seed=seed, n_train=len(yr),
                       accuracy=accuracy_score(y[te], yp), balanced_acc=balanced_accuracy_score(y[te], yp),
                       f1_macro=f1_score(y[te], yp, average="macro", labels=list(range(7)), zero_division=0),
                       recall_mel=recall_score(y[te], yp, labels=[6], average=None, zero_division=0)[0],
                       t_resample_s=t_res, t_fit_s=t_fit,
                       train_counts=json.dumps(np.bincount(yr, minlength=7).tolist()))
            json.dump(rec, open(ck, "w"))
            print(f"fold {fold_id} {nama:18s} F1m={rec['f1_macro']:.4f} balAcc={rec['balanced_acc']:.4f} "
                  f"mel={rec['recall_mel']:.3f} ntrain={len(yr)} fit={t_fit:.0f}s", flush=True)
        fold_id += 1

# %% [3] Gabungkan + bandingkan berpasangan dgn SMOTE utama (k=5, 'auto')
from scipy import stats
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*_fold*.json")))]
sens = pd.DataFrame(rows)
utama = pd.read_csv(os.path.join(MAIN, "cv_results_grouped.csv"))
ref = utama[utama.scenario == "SMOTE"][["scenario","fold","seed","n_train","accuracy","balanced_acc","f1_macro",
                                         "recall_mel","t_resample_s","t_fit_s","train_counts"]].copy()
ref["scenario"] = "SMOTE k=5 (utama)"
all_ = pd.concat([ref, sens], ignore_index=True); all_.to_csv(os.path.join(OUT, "sensitivitas_smote_per_fold.csv"), index=False)

K, ntr, nte = 10, 8012, 2003; fac = 1/K + nte/ntr
tab = []
for nama in all_.scenario.unique():
    a = all_[all_.scenario == nama].set_index("fold").sort_index()
    r = dict(varian=nama, n_fold=len(a), n_train=round(a.n_train.mean()),
             f1_macro=f"{a.f1_macro.mean():.4f} ± {a.f1_macro.std():.4f}",
             bal_acc=f"{a.balanced_acc.mean():.4f}", recall_mel=f"{a.recall_mel.mean():.3f}",
             accuracy=f"{a.accuracy.mean():.4f}", waktu_latih_s=round(a.t_fit_s.mean()))
    if nama != "SMOTE k=5 (utama)" and len(a) == K:
        b = all_[all_.scenario == "SMOTE k=5 (utama)"].set_index("fold").sort_index()
        d = a.f1_macro - b.f1_macro; se = np.sqrt(fac * d.var(ddof=1)); tc = stats.t.ppf(.975, K-1)
        r.update(selisih_F1_vs_k5=f"{d.mean():+.4f} [{d.mean()-tc*se:+.4f}, {d.mean()+tc*se:+.4f}]",
                 p_terkoreksi=round(2*stats.t.sf(abs(d.mean()/se), K-1), 3),
                 p_wilcoxon=round(stats.wilcoxon(a.f1_macro, b.f1_macro).pvalue, 3))
    tab.append(r)
tab = pd.DataFrame(tab); print(tab.to_string(index=False)); tab.to_csv(os.path.join(OUT, "tabel_sensitivitas_smote.csv"), index=False)

# %% [4] Pemeriksaan visual citra sintetis (satu fold, kelas df & mel): asli vs tetangga vs sintetis
import matplotlib.pyplot as plt
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
tr, te = next(iter(cv.split(X, y, groups=lesion)))
Xtr, ytr = X[tr], y[tr]; n0 = len(ytr)
Xr, yr = SMOTE(k_neighbors=5, random_state=42).fit_resample(Xtr, ytr)
sint, ysint = Xr[n0:], yr[n0:]                                    # imblearn menaruh sampel sintetis di belakang
fig, ax = plt.subplots(3, 8, figsize=(10, 4.2), dpi=200)
rng = np.random.default_rng(0)
for row, (c, nama) in enumerate([(3, "df"), (5, "vasc"), (6, "mel")]):
    asli = Xtr[ytr == c]; sc = sint[ysint == c]
    for j in range(4):
        ax[row, j].imshow(asli[rng.integers(len(asli))].reshape(28, 28, 3).astype("uint8"))
        ax[row, 4+j].imshow(np.clip(sc[rng.integers(len(sc))], 0, 255).reshape(28, 28, 3).astype("uint8"))
    ax[row, 0].set_ylabel(nama)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_title("asli", loc="left", fontsize=8); ax[0, 4].set_title("sintetis (SMOTE)", loc="left", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "contoh_sintetis.png")); plt.show()
# Catatan: urutan piksel pada CSV Kaggle = baris-ke-baris, tiap piksel (R,G,B) berurutan -> reshape(28,28,3) benar.
# Jika gambar asli terlihat berwarna-warni acak / bergaris, urutan reshape perlu disesuaikan.
