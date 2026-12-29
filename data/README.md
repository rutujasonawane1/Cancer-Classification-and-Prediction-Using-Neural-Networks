# Data Directory

By default, `src/data_loader.py` automatically loads the **Breast Cancer Wisconsin** dataset from `scikit-learn` (`load_breast_cancer(as_frame=True)`) and remaps labels to:
- `0` = Benign
- `1` = Malignant

To use a local CSV instead, place it at `data/breast_cancer.csv` with either:
- a `target` column (`0` = Benign, `1` = Malignant), or
- a `diagnosis` column (`B`/`Benign` or `M`/`Malignant`).
