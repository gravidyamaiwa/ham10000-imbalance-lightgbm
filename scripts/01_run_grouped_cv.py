# =====================================================================
# REVISI JURNAL HAM10000 - CV per-lesi (grouped) + metrik per kelas + waktu
# Jalankan di Google Colab. Tiap blok "# %%" = satu sel.
# Prasyarat: upload ke Google Drive:  hmnist_28_28_RGB.csv  dan  HAM10000_metadata.csv
# (keduanya ada di dataset Kaggle "Skin Cancer MNIST: HAM10000")
# =====================================================================

# %% [1] Install (lihat requirements.txt). Di Colab: !pip -q install -r requirements.txt lalu restart runtime.
#      Di Colab, untuk membaca data dari Drive:  from google.colab import drive; drive.mount('/content/drive')
#      lalu  export HAM_DIR=/content/drive/MyDrive/HAM10000  (atau os.environ["HAM_DIR"]=... sebelum sel 2)

# %% [2] Konfigurasi
import os, time, json, platform
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, RepeatedStratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek, SMOTEENN
import lightgbm as lgb

SMOKE = os.environ.get("SMOKE") == "1"          # hanya untuk uji cepat, JANGAN dipakai di Colab
DIR   = os.environ.get("HAM_DIR", "data")                 # folder berisi hmnist_28_28_RGB.csv dan HAM10000_metadata.csv
OUT   = os.environ.get("HAM_OUT", "results/grouped")      # keluaran + checkpoint per fold
os.makedirs(OUT, exist_ok=True)

SEEDS = [42, 43]            # 2 pengulangan x 5 lipatan = 10 lipatan (sama seperti eksperimen awal)
N_SPLITS = 5
RUN_SENSITIVITY = False     # True = tambah uji sensitivitas k_neighbors (+~40% waktu)

# HARUS sama dengan konfigurasi eksperimen awal (cocokkan dengan PARAMS di notebook-mu!)
PARAMS = dict(objective="multiclass", num_class=7, n_estimators=150, max_depth=6,
              learning_rate=0.1, colsample_bytree=0.3, max_bin=63,
              random_state=42, n_jobs=-1, verbose=-1)
CLASSES = ["akiec", "bcc", "bkl", "df", "nv", "vasc", "mel"]      # kode 0..6
DX2LABEL = {c: i for i, c in enumerate(CLASSES)}

# %% [3] Muat data + sambungkan lesion_id
if SMOKE:
    rng = np.random.default_rng(0); n = 700
    lab = rng.choice(7, n, p=[.04,.05,.1,.02,.6,.03,.16])
    X = pd.DataFrame(rng.integers(0, 255, (n, 2352)).astype("float32"))
    y = lab; lesion = np.array([f"L{i//2}" for i in range(n)])      # 2 gambar per lesi
else:
    px = pd.read_csv(os.path.join(DIR, "hmnist_28_28_RGB.csv"))
    meta = pd.read_csv(os.path.join(DIR, "HAM10000_metadata.csv"))
    assert len(px) == len(meta) == 10015
    y = px["label"].values
    X = px.drop(columns=["label"]).astype("float32")
    assert X.shape == (10015, 2352)
    # PENTING: CSV piksel tidak punya image_id. Urutan baris diasumsikan sama dengan metadata
    # (urutan asli Kaggle). Kita VERIFIKASI: kelas (dx) tiap baris harus sama dengan label-nya.
    dx_label = meta["dx"].map(DX2LABEL).values
    match = (dx_label == y).mean()
    print(f"Kecocokan dx metadata vs label CSV (per baris): {match:.4f}")
    assert match == 1.0, ("Urutan baris TIDAK cocok dengan metadata. Jangan lanjut; "
                          "hubungi saya dengan output sel ini.")
    lesion = meta["lesion_id"].values

# ringkasan lesi (untuk Tabel 1 / Methods): jumlah gambar & lesi
n_img, n_les = len(y), len(set(lesion))
per_les = pd.Series(lesion).value_counts()
print(f"Gambar: {n_img} | Lesi unik: {n_les} | lesi dg >1 gambar: {(per_les>1).sum()} "
      f"| gambar yg lesinya punya >1 gambar: {int(per_les[per_les>1].sum())}")
cls_tab = pd.DataFrame({"gambar": pd.Series(y).map(dict(enumerate(CLASSES))).value_counts(),
                        "lesi": pd.Series(lesion).groupby(pd.Series(y).map(dict(enumerate(CLASSES))).values).nunique()})
cls_tab["persen_gambar"] = (cls_tab.gambar / n_img * 100).round(2)
print(cls_tab); cls_tab.to_csv(os.path.join(OUT, "ringkasan_kelas_lesi.csv"))

# %% [4] Kuantifikasi kebocoran pada split LAMA (per-gambar), tanpa melatih model
# Berapa % gambar uji yang punya "saudara" (lesi sama) di data latih?
rows = []
for k, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(X, y)):
    tr_les = set(lesion[tr]); te_les = lesion[te]
    leak = np.array([l in tr_les for l in te_les])
    rows.append(dict(fold=k, n_test=len(te), n_test_with_sibling_in_train=int(leak.sum()),
                     pct=round(100 * leak.mean(), 2)))
leak_df = pd.DataFrame(rows); print(leak_df); print("Rata-rata % gambar uji dengan lesi sama di data latih:",
                                                     leak_df.pct.mean().round(2))
leak_df.to_csv(os.path.join(OUT, "kebocoran_split_lama.csv"), index=False)

# %% [5] Skenario
def scenarios():
    s = {
     "Baseline":            (None, False),
     "Class Weighting":     (None, True),
     "Random Oversampling": (RandomOverSampler(random_state=42), False),
     "Random Undersampling":(RandomUnderSampler(random_state=42), False),
     "SMOTE":               (SMOTE(k_neighbors=5, random_state=42), False),
     "Borderline-SMOTE":    (BorderlineSMOTE(k_neighbors=5, random_state=42), False),
     "ADASYN":              (ADASYN(n_neighbors=5, random_state=42), False),
     "SMOTE-Tomek":         (SMOTETomek(smote=SMOTE(k_neighbors=5, random_state=42), random_state=42), False),
     "SMOTE-ENN":           (SMOTEENN(smote=SMOTE(k_neighbors=5, random_state=42), random_state=42), False),
    }
    if RUN_SENSITIVITY:
        for k in (3, 10):
            s[f"SMOTE k={k}"]  = (SMOTE(k_neighbors=k, random_state=42), False)
            s[f"ADASYN k={k}"] = (ADASYN(n_neighbors=k, random_state=42), False)
    return s

def per_class_metrics(yt, yp):
    labs = list(range(7))
    cm = confusion_matrix(yt, yp, labels=labs)
    out = {}
    f1 = f1_score(yt, yp, labels=labs, average=None, zero_division=0)
    pr = precision_score(yt, yp, labels=labs, average=None, zero_division=0)
    rc = recall_score(yt, yp, labels=labs, average=None, zero_division=0)
    for i, c in enumerate(CLASSES):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        out[f"f1_{c}"] = f1[i]; out[f"precision_{c}"] = pr[i]; out[f"recall_{c}"] = rc[i]
        out[f"specificity_{c}"] = tn / (tn + fp) if (tn + fp) else np.nan
    return out, cm

# %% [6] Loop utama (checkpoint per lipatan -> aman kalau Colab putus; jalankan ulang sel ini untuk lanjut)
def run():
    fold_id = 0
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups=lesion):
            ck = os.path.join(OUT, f"fold{fold_id:02d}.json")
            if os.path.exists(ck):
                print("lewati (sudah ada)", ck); fold_id += 1; continue
            # bukti tidak ada kebocoran lesi
            assert len(set(lesion[tr]) & set(lesion[te])) == 0
            Xtr, ytr = X.iloc[tr].values, y[tr]; Xte, yte = X.iloc[te].values, y[te]
            recs, cms, probs = [], {}, {}
            for name, (sampler, cw) in scenarios().items():
                t0 = time.time()
                if sampler is not None:
                    Xr, yr = sampler.fit_resample(Xtr, ytr)
                else:
                    Xr, yr = Xtr, ytr
                t_resample = time.time() - t0
                sw = compute_sample_weight("balanced", yr) if cw else None
                t1 = time.time()
                m = lgb.LGBMClassifier(**PARAMS); m.fit(Xr, yr, sample_weight=sw)
                t_fit = time.time() - t1
                t2 = time.time(); P = m.predict_proba(Xte); t_pred = time.time() - t2
                yp = P.argmax(1)
                pc, cm = per_class_metrics(yte, yp)
                rec = dict(scenario=name, fold=fold_id, seed=seed, n_train=len(yr), n_test=len(yte),
                           accuracy=accuracy_score(yte, yp), balanced_acc=balanced_accuracy_score(yte, yp),
                           f1_macro=f1_score(yte, yp, average="macro", labels=list(range(7)), zero_division=0),
                           t_resample_s=t_resample, t_fit_s=t_fit, t_predict_s=t_pred,
                           train_counts=json.dumps(np.bincount(yr, minlength=7).tolist()),
                           mem_train_MB=round(Xr.nbytes / 1e6, 1), **pc)
                recs.append(rec); cms[name] = cm.tolist(); probs[name] = P.round(5).tolist()
                print(f"fold {fold_id} {name:22s} F1m={rec['f1_macro']:.4f} acc={rec['accuracy']:.4f} "
                      f"fit={t_fit:.0f}s", flush=True)
            json.dump(dict(records=recs, cms=cms, probs=probs, test_idx=te.tolist(), y_test=yte.tolist()),
                      open(ck, "w"))
            fold_id += 1
run()

# %% [7] Gabungkan hasil -> CSV, matriks konfusi agregat, ringkasan
import glob
recs, cm_sum = [], {}
for f in sorted(glob.glob(os.path.join(OUT, "fold*.json"))):
    d = json.load(open(f)); recs += d["records"]
    for k, v in d["cms"].items(): cm_sum[k] = cm_sum.get(k, 0) + np.array(v)
res = pd.DataFrame(recs); res.to_csv(os.path.join(OUT, "cv_results_grouped.csv"), index=False)
print("lipatan terkumpul:", res.fold.nunique())
cols = ["accuracy", "balanced_acc", "f1_macro"] + [f"f1_{c}" for c in CLASSES]
summ = res.groupby("scenario")[cols].agg(["mean", "std"]).round(4); print(summ)
rc = ["recall_"+c for c in CLASSES]; sp = ["specificity_"+c for c in CLASSES]
print(res.groupby("scenario")[rc].mean().round(3)); print(res.groupby("scenario")[sp].mean().round(3))
print(res.groupby("scenario")[["t_resample_s","t_fit_s","t_predict_s","n_train","mem_train_MB"]].mean().round(2))
for k in ("Baseline", "ADASYN"):    # matriks konfusi agregat (JUMLAH), seluruh 10 lipatan
    print(k); print(pd.DataFrame(cm_sum[k], index=CLASSES, columns=CLASSES))
    pd.DataFrame(cm_sum[k], index=CLASSES, columns=CLASSES).to_csv(os.path.join(OUT, f"confusion_counts_{k}.csv"))
print("Hardware:", platform.platform(), "| CPU:", os.cpu_count())
