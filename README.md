# Class imbalance handling on HAM10000 with LightGBM (lesion-grouped cross-validation)

Code, fold indices and result files for the manuscript **"A Comparison of Class Imbalance Handling Methods on the HAM10000 Dataset Using LightGBM"** (submitted to *Jurnal Riset Informatika*).

Nine scenarios are compared with LightGBM on the 28x28 RGB pixel version of HAM10000 (2,352 features per image): Baseline, Class Weighting, Random Oversampling (ROS), Random Undersampling (RUS), SMOTE, Borderline-SMOTE, ADASYN, SMOTE-Tomek and SMOTE-ENN.

> **Not for clinical use.** This is a methodological comparison on a public benchmark. Melanoma recall stays at about 0.40 for the best methods, the predicted probabilities are not calibrated, and no external validation was done.

## Design

- Data: `hmnist_28_28_RGB.csv` (10,015 images) linked by row order to `HAM10000_metadata.csv` (7,470 lesions). The link is verified (diagnosis of every row = class label).
- Evaluation: `StratifiedGroupKFold` (5 folds, group = `lesion_id`, seeds 42 and 43) = 10 folds. All images of a lesion are in the same fold.
- Resampling is applied **to the training part of each fold only**; the test part keeps its original class distribution.
- Same LightGBM configuration in every scenario: multiclass, 150 trees, max_depth 6, learning_rate 0.1, colsample_bytree 0.3, max_bin 63, random_state 42. No hyperparameter search.
- Resamplers: random_state 42, default sampling strategy ('auto'), k_neighbors / n_neighbors = 5.
- Statistics: paired Wilcoxon, Nadeau–Bengio corrected resampled t-test, Holm correction, 95% CIs, Hedges-corrected paired effect sizes.

## Repository layout

| Path | Content |
|---|---|
| `scripts/01_run_grouped_cv.py` | Main experiment (9 scenarios x 10 folds; checkpoint per fold) |
| `scripts/02_sensitivity_smote.py` | Sensitivity of SMOTE to k_neighbors (3, 10) and partial oversampling (ratio 0.25, 0.50); example synthetic images |
| `scripts/03_statistics.py` | Paired tests, Holm correction, confidence intervals |
| `scripts/04_effect_sizes.py` | Paired standardized effect sizes (d_z, Hedges g_z) |
| `scripts/05_threshold_analysis.py` | Melanoma threshold analysis (AUC, recall/specificity by threshold) |
| `scripts/06_make_figures.py` | Figures 1–3 of the manuscript |
| `results/grouped/` | `cv_results_grouped.csv` (per scenario and fold), `fold00..09.json` (confusion matrices, predicted probabilities, test indices), `fold_indices.csv`, `kebocoran_split_lama.csv` (leakage of the earlier image-level split) |
| `results/sensitivity/` | SMOTE sensitivity table |
| `results/analysis/` | Threshold, AUC, effect-size, calibration and per-class tables |
| `data/` | Put the two HAM10000 CSV files here (not included, see `data/README.md`) |

**Fold indices.** `results/grouped/fold_indices.csv` lists, for every fold (0–9; seed 42 = folds 0–4, seed 43 = folds 5–9), the row index (0-based, in `hmnist_28_28_RGB.csv`) of the test images, with class label. The training part of a fold is all other rows. Each image appears exactly once as a test image per seed.

## Quick start

```bash
git clone https://github.com/<your-username>/ham10000-imbalance-lightgbm.git
cd ham10000-imbalance-lightgbm
pip install -r requirements.txt
# put hmnist_28_28_RGB.csv and HAM10000_metadata.csv in data/

python scripts/03_statistics.py results/grouped/cv_results_grouped.csv     # statistics from the shipped results
python scripts/04_effect_sizes.py results/grouped/cv_results_grouped.csv
python scripts/05_threshold_analysis.py results/grouped
python scripts/06_make_figures.py

# full re-run (about 25 minutes per fold on a 2-core CPU, i.e. about 4 hours; resumes from checkpoints)
python scripts/01_run_grouped_cv.py
python scripts/02_sensitivity_smote.py      # about 35 minutes per variant (10 folds)
```

Environment variables: `HAM_DIR` (data folder, default `data`), `HAM_OUT` (main results, default `results/grouped`), `HAM_OUT_SENS` (default `results/sensitivity`).
On Google Colab, mount Drive and set `HAM_DIR` to the folder holding the CSV files.

## Main results (mean over ten folds)

| Scenario | Accuracy | Balanced acc. | Macro F1 | Melanoma recall |
|---|---|---|---|---|
| Baseline | 0.7301 | 0.3208 | 0.3588 ± 0.0257 | 0.206 |
| Class Weighting | 0.7261 | 0.3874 | 0.4195 ± 0.0230 | 0.315 |
| Random Oversampling | 0.7249 | 0.3714 | 0.4046 ± 0.0257 | 0.298 |
| Random Undersampling | 0.5195 | 0.4589 | 0.3309 ± 0.0148 | 0.461 |
| SMOTE | 0.7037 | 0.4330 | 0.4449 ± 0.0149 | 0.404 |
| Borderline-SMOTE | 0.7066 | 0.4223 | 0.4420 ± 0.0254 | 0.390 |
| ADASYN | 0.7011 | 0.4335 | 0.4449 ± 0.0179 | 0.401 |
| SMOTE-Tomek | 0.7037 | 0.4329 | 0.4452 ± 0.0149 | 0.402 |
| SMOTE-ENN | 0.5898 | 0.4788 | 0.4246 ± 0.0149 | 0.711 |

Under lesion-grouped folds, SMOTE, Borderline-SMOTE, ADASYN and SMOTE-Tomek are statistically comparable, and Class Weighting is not significantly worse than ADASYN while training about 2.8 times faster. The earlier image-level split (about 39% of test images had an image of the same lesion in training) gave higher scores (ADASYN Macro F1 0.4918 versus 0.4449).

## Reproducibility notes

- Python 3.13, scikit-learn 1.6.1, imbalanced-learn 0.14.2, LightGBM 4.6.0 (Google Colab, 2-core CPU, no GPU). Timings are indicative.
- Fold partitions are fixed by the seeds 42 and 43 and are also stored in `results/grouped/fold_indices.csv`.
- Class counts after resampling and fit/resampling/prediction times of every fold are in `cv_results_grouped.csv` (columns `train_counts`, `t_resample_s`, `t_fit_s`, `t_predict_s`).
- Threshold values in the melanoma threshold analysis that reach a fixed recall were chosen on the test part of each fold (an optimistic illustration, see the manuscript).

## License and data

Code: MIT License (see `LICENSE`). The HAM10000 data are **not** included and are licensed CC BY-NC 4.0 by their authors; please cite Tschandl et al. (2018), *Scientific Data* 5:180161.

## Citation

If you use this code, please cite the manuscript (reference to be added after publication).
