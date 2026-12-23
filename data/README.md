# Data (not included)

The HAM10000 data are **not** redistributed here (license CC BY-NC 4.0). Download them and place these two files in this folder:

- `hmnist_28_28_RGB.csv` – Kaggle, "Skin Cancer MNIST: HAM10000" (https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- `HAM10000_metadata.csv` – same Kaggle dataset (contains `lesion_id` and `dx`)

The original dataset is archived at Harvard Dataverse: https://doi.org/10.7910/DVN/DBW86T
Reference: Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.

The pixel file has no image identifier. Script `01` links it to the metadata by row order and **checks** that the diagnosis (`dx`) of every row equals the class label of the same row (100% agreement is required, otherwise the script stops).
