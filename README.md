# Cancer Classification and Prediction Using Neural Networks

A modular, reproducible Python project that classifies tumors from the **Breast Cancer Wisconsin** dataset as **Benign (0)** or **Malignant (1)** using a TensorFlow/Keras Multilayer Perceptron (MLP).

> **Clinical / Educational Disclaimer:** This project is an educational decision-support prototype, **not** a medical diagnosis system. It must not be used for clinical decision-making without qualified medical supervision.

## Project Structure

```text
Project-2-/
├── Breast_Cancer_Classification_with_Neural_Network.ipynb  # Original exploratory notebook
├── data/                         # Optional local CSV fallback (breast_cancer.csv)
├── notebooks/                    # Exploratory notebook directory
├── artifacts/                    # Saved scaler, feature metadata, test split, best_model.keras
├── reports/
│   ├── metrics.json              # Evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
│   ├── training_history.json     # Per-epoch training/validation history
│   └── figures/
│       ├── training_curves.png   # Loss & accuracy curves
│       ├── confusion_matrix.png  # Confusion matrix heatmap
│       └── roc_curve.png         # ROC curve plot
├── src/
│   ├── data_loader.py            # Load sklearn/CSV data, remap labels (0=Benign, 1=Malignant), clean
│   ├── preprocess.py             # Stratified split, StandardScaler (fit on train only), save artifacts
│   ├── model.py                  # Configurable Keras MLP with BatchNorm, Dropout, EarlyStopping
│   ├── train.py                  # End-to-end training pipeline & plots
│   ├── evaluate.py               # Metrics report, confusion matrix, ROC curve
│   └── predict.py                # CLI & importable predict_tumor() with validation
├── app.py                        # Lightweight Streamlit UI for interactive prediction
├── requirements.txt
└── README.md
```

## Dataset & Label Convention

- **Dataset:** Breast Cancer Wisconsin (569 samples, 30 numeric features across `mean`, `error`, and `worst` groups).
- **Core measurements:** radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.
- **Label convention (enforced everywhere):**
  - `0` = **Benign** (Non-Cancerous)
  - `1` = **Malignant** (Cancerous)
  *(Note: `sklearn.datasets.load_breast_cancer()` defaults to the opposite mapping; `src/data_loader.py` explicitly inverts it so that `0 = Benign` and `1 = Malignant`.)*

## Setup (Virtual Environment)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

### 1. Train the Model
```powershell
python -m src.train
```
Optional flags: `--csv`, `--epochs`, `--batch-size`, `--lr`, `--dropout`, `--patience`, `--seed`.

### 2. Evaluate on the Test Set
```powershell
python -m src.evaluate
```
Prints Accuracy, Precision, Recall, F1 Score, ROC-AUC, and Confusion Matrix, and saves plots to `reports/figures/`.

### 3. Run Predictions
```powershell
# Demo prediction on one Benign and one Malignant sample
python -m src.predict --sample

# Predict from a JSON file (30-element list or {feature_name: value} dict)
python -m src.predict --input-json path\to\sample.json

# Predict from a CSV file
python -m src.predict --input-csv path\to\samples.csv
```

### 4. Launch the Interactive UI (Optional)
```powershell
streamlit run app.py
```

## Methodology

1. **Data Cleaning:** Checks and imputes missing numeric values with medians; drops duplicate records.
2. **Preprocessing:** Stratified 80/20 train/test split; `StandardScaler` fit strictly on training data to prevent leakage.
3. **Neural Network:** Keras `Sequential` MLP (`64 -> 32 -> 1`) with `ReLU` activations, `BatchNormalization`, `Dropout(0.3)`, `sigmoid` output, `binary_crossentropy` loss, `Adam` optimizer (`lr=1e-3`), and `EarlyStopping` + `ModelCheckpoint`.
4. **Validation:** `predict.py` checks feature count (30), rejects NaN/Inf values, and warns if any measurement falls outside the training min/max range.
