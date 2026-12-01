# Ant Colony Optimization for MLP Hyperparameter Search in Antitubercular Activity Prediction

Code, dataset, molecular fingerprints, checkpoints, and trained model weights for the study:

> **Ant Colony Optimization for Multilayer Perceptron Hyperparameter Search in Antitubercular Activity Prediction against *Mycobacterium tuberculosis***  
> Roji Ihsan Azmi (`103012330225`)

---

## Overview

This repository implements an *in silico* binary classification pipeline to predict **whole-cell antituberculosis activity** against *Mycobacterium tuberculosis* using **PaDEL-Descriptor** molecular fingerprints and a **Multilayer Perceptron (MLP)** tuned via **Continuous Ant Colony Optimization (`ACO-R`)** from [`ikn-library`](https://ikn-library.readthedocs.io/en/latest/).

### Models Compared

| Model | Description |
|---|---|
| **Random Classifier** | Stratified random baseline (`DummyClassifier`) |
| **MLP Baseline-1 (1 HL)** | Conventional MLP with `(64,)` hidden units |
| **MLP Baseline-2 (2 HL)** | Conventional MLP with `(64, 128)` hidden units |
| **MLP Baseline-3 (3 HL)** | Conventional MLP with `(64, 128, 256)` hidden units |
| **MLP + Random Search** | Equal-budget (300 evaluations × 3 runs) random hyperparameter search |
| **MLP + ACO (Proposed)** | `ACO-R` hyperparameter search (`population_size` ∈ `{10, 20, 30}`, 300-evaluation budget each) |

---

## Dataset & Preprocessing

- **Source:** ChEMBL target `CHEMBL360` (*Mycobacterium tuberculosis* whole-cell MIC, ChEMBL_37 release) stored in `Dataset_AntiTB_CHEMBL360.xlsx` (sheet `Dataset`). See `README_Dataset_AntiTB_CHEMBL360.md` for full dataset curation details and limitations.
- **Size & Class Balance:** **22,039** unique standardized compounds:
  - **Active (`Label = 1`, MIC ≤ 10 µM):** 9,933 (45.1%)
  - **Inactive (`Label = 0`, MIC > 10 µM):** 12,106 (54.9%)
- **Features:** **881-bit** PaDEL-Descriptor fingerprints (`padel_fingerprints_chembl360.csv`), reduced to **692 non-constant features** after fitting a zero-variance filter strictly on `X_train`.
- **Splits:**
  - Stratified 80:20 train/test split → `X_train` (**17,631**), `X_test` (**4,408**, held out until final evaluation).
  - Stratified 70:30 train-fit/validation split from `X_train` → `X_train_fit` (**12,341**), `X_val` (**5,290**).

---

## Search Space & Best Configuration

`ACO-R` optimizes `fitness = 1 - val_F1` on `X_val` using `MLPACOProblem` (`mlp_common.py`) with early stopping (`max_epochs=150`, `patience=15`, `min_epochs=40`, best-epoch weights restored) and an equal budget of **300 evaluations** per population size:

| Hyperparameter | Search Range | Selected (`pop=10`) |
|---|---|---|
| Hidden layers | `1 – 3` | `1` |
| Neurons per layer | `64 – 384` | `(384,)` |
| Learning rate | `3e-5 – 5e-3` (log-scale) | `0.000031` |
| Dropout | `0.15 – 0.40` | `0.156` |
| Batch size | `32 – 64` | `36` |
| Epoch budget | Determined by early stopping | `48` |

---

## Results Summary

All neural models are refit from scratch on `X_train` across **10 seeds** (`42, 142, ..., 942`) for held-out test evaluation, and independently evaluated via **5-fold × 3-repeat Stratified K-Fold CV (15 folds)** strictly on `X_train`.

| Model | Accuracy | Precision | Recall | Test F1 (10 seeds) | Test AUC-ROC (10 seeds) | Train CV F1 (15 folds) |
|---|---|---|---|---|---|---|
| **MLP + ACO (Proposed)** | **0.7995** | **0.7862** | **0.7640** | **0.7744 ± 0.0056** | **0.8691 ± 0.0013** | **0.7610 ± 0.0122** |
| MLP + Random Search | 0.7887 | 0.7764 | 0.7535 | 0.7621 ± 0.0151 | 0.8624 ± 0.0014 | 0.7496 ± 0.0217 |
| MLP Baseline-3 (3 HL) | 0.7854 | 0.7717 | 0.7465 | 0.7579 ± 0.0100 | 0.8563 ± 0.0028 | 0.7467 ± 0.0152 |
| MLP Baseline-2 (2 HL) | 0.7828 | 0.7809 | 0.7233 | 0.7497 ± 0.0118 | 0.8535 ± 0.0023 | 0.7476 ± 0.0145 |
| MLP Baseline-1 (1 HL) | 0.7769 | 0.7741 | 0.7149 | 0.7426 ± 0.0091 | 0.8470 ± 0.0028 | 0.7384 ± 0.0241 |
| Random Classifier | 0.5025 | 0.4483 | 0.4499 | 0.4491 | 0.4978 | — |

On the held-out test set, **MLP + ACO** outperforms the best conventional baseline (`MLP Baseline-3`) by **+0.0165 F1** (+2.18%; paired bootstrap `P(dF1 > 0) = 1.000`, Mann-Whitney `p = 0.002`) and outperforms `MLP + Random Search` by **+0.0124 F1** (`P(dF1 > 0) = 1.000`, Mann-Whitney `p = 0.006`).

---

## Repository Structure

```text
.
├── eksperimen_ta_chembl360_v30_revised.ipynb   # Main end-to-end experiment notebook
├── mlp_common.py                               # TorchMLP, training loop, and MLPACOProblem
├── aco_worker.py                               # Parallel worker for ACO-R hyperparameter search
├── rs_worker.py                                # Parallel worker for Random Search / TPE baseline
├── Dataset_AntiTB_CHEMBL360.xlsx               # Curated ChEMBL360 dataset (22,039 compounds)
├── README_Dataset_AntiTB_CHEMBL360.md          # Dataset curation documentation (Indonesian)
├── molecules.smi                               # Exported SMILES for PaDEL-Descriptor
├── df_clean_labels_for_padel_merge.csv         # PaDEL_ID to ChEMBL_ID / Label mapping
├── padel_fingerprints_chembl360.csv            # Precomputed 881-bit PaDEL fingerprints
├── mlp_aco_final.pt                            # Saved PyTorch checkpoint of representative MLP+ACO model
├── aco_checkpoints_equal_budget/               # Cached ACO-R results & logs (pop=10, 20, 30)
├── search_baselines_equal_budget/              # Cached Random Search results & logs (runs 0, 1, 2)
└── README.md
```

---

## Requirements & Setup

### Python Dependencies

- Python 3.10+
- PyTorch (CUDA recommended for training/search speed; CPU fallback supported)
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `openpyxl`
- `ikn-library[ml]`
- `padelpy` *(only needed if recomputing fingerprints from `molecules.smi`; Java runtime required by PaDEL-Descriptor)*
- `optuna` *(optional, only needed if enabling `RUN_TPE = True` in Section 12.6)*

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn scipy openpyxl padelpy optuna "ikn-library[ml]"
```

---

## Reproducing the Experiment

1. Clone this repository and open `eksperimen_ta_chembl360_v30_revised.ipynb` in Jupyter / VS Code.
2. Run all cells sequentially:
   - **Precomputed fingerprints:** Because `padel_fingerprints_chembl360.csv` is already present, Section 7 skips PaDEL computation and loads the matrix directly.
   - **Cached search checkpoints:** Sections 12.2 and 12.6 automatically load results from `aco_checkpoints_equal_budget/` and `search_baselines_equal_budget/` if present. Delete those checkpoint files/folders if you want to re-run the searches from scratch.
   - **Note on `rs_worker.py`:** Executing Section 12.6's `%%writefile rs_worker.py` cell writes the exact `rs_worker.py` implementation used for `search_baselines_equal_budget/`.

### Loading the Saved Model (`mlp_aco_final.pt`)

```python
import torch
from mlp_common import TorchMLP, predict_torch_mlp

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("mlp_aco_final.pt", map_location=device)

model = TorchMLP(
    ckpt["input_dim"],
    ckpt["hidden_sizes"],
    dropout=ckpt["dropout"],
).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()
```
