<div align="center">

# 🧠 Tabular MLP Ensemble

**A from-scratch PyTorch ensemble of 24 neural networks for 6-class tabular classification**

*YPZ312 ÇKA Challenge · Kaggle course competition*

<p>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white"/>
  <img src="https://img.shields.io/badge/Macro--F1-0.8539-2ea44f?style=for-the-badge"/>
</p>

</div>

---

## 📌 Overview

The task is to classify **6 imbalanced classes** from **30 numerical features** (18,000 train rows, 6,000 test rows), scored on **macro-F1**.

Rules: **no off-the-shelf classifiers, no external data and no pre-trained weights**. Every network, the training loop and the optimizer are written from scratch in PyTorch.

The final model is a **weighted ensemble of 24 networks**: 6 architecture variants × 4 random seeds. It is inspired by recent tabular deep-learning research (TabM, ICLR 2025).

| Metric | Score |
|---|---|
| 🏆 **Kaggle public macro-F1 (final)** | **0.85390** |
| Hold-out macro-F1 (80/20 split) | 0.8397 · accuracy 85.5% |
| Cross-validated OOF macro-F1 | 0.84623 |

> 👤 Built as team **MSN** for the YPZ312 course competition. **My role:** data analysis, preprocessing, validation strategy and performance analysis.

---

## 🏗️ Architecture

```text
 30 raw features
       │
       ▼
 Scaling (StandardScaler / Quantile→Normal) ── fit on train folds only
       │
       ▼
 Partial whitening  V·max(λ, 0.05)^-0.25·Vᵀ   (decorrelates features)
       │
       ▼
 Cosine numerical embedding  (per-feature, d = 8–16, σ = 0.1)
       │
       ▼
 ┌────────────────────────────────────────────┐
 │ BatchEnsemble MLP (TabM-style)             │
 │  shared weight matrix + per-member r, s    │
 │  scaling vectors, biases and output heads  │
 │  3 hidden layers · ReLU · dropout 0.1      │
 │  residual connections scaled 1/√(depth−1)  │
 │  16–32 members, outputs averaged           │
 └────────────────────────────────────────────┘
       │
       ▼
 Weighted softmax average of 24 networks ──► argmax ──► class 0–5
```

### Ensemble members

| Model | Type | Width × Depth | Members | Epochs | Weight |
|---|---|---|---|---|---|
| `legacy_30_tabm_lowfreq_muon` | BatchEnsemble MLP | 192 × 3 | 16 | 149 | 0.3375 |
| `v15_14` | Residual BatchEnsemble + soft-F1 loss | 192 × 3 | 16 | 147 | 0.1875 |
| `v21_00` | `v15_14` with 32 members | 192 × 3 | 32 | 147 | 0.1875 |
| `20_partial_smooth` | BatchEnsemble + whitening | 192 × 3 | 16 | 147 | 0.125 |
| `legacy_32_lowfreq_quantile` | Single MLP, quantile scaling | 256 × 3 | 1 | 35 | 0.1125 |
| `legacy_35_lowfreq_slow` | Single MLP, slow LR | 256 × 3 | 1 | 77 | 0.05 |

Each variant is trained with 4 seeds (7101–7104).

---

## ⚙️ Training Details

- **Custom Muon optimizer** for the hidden weight matrices: momentum 0.95, Nesterov, 5-step Newton–Schulz orthogonalization. **AdamW** for all other parameters.
- **Loss:** class-weighted cross-entropy with weights ∝ n_c^-0.25, optional label smoothing, plus a `0.15 × (1 − soft macro-F1)` term for the residual models. In BatchEnsemble models the loss is applied to each member separately.
- **Batch size** 512, gradient clipping at norm 5, weight decay on hidden matrices only.
- **Validation:** stratified K-fold out-of-fold predictions for model selection, with early stopping (max 260 epochs, patience 35). Final models are then retrained on all 18,000 rows for a **fixed number of epochs**. The code asserts that no validation labels are read at that stage.
- **Leak-safe:** the `id` column is never used as a feature, scalers are fit only on training rows, and test data is only used for the forward pass.
- **Fully deterministic:** fixed seeds and deterministic CUDA.

---

## 📊 Results

### Hold-out confusion matrix (3,600 samples)

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | F1 |
|---|---|---|---|---|---|---|---|
| **0** | **879** | 23 | 28 | 20 | 6 | 5 | 0.907 |
| **1** | 24 | **656** | 17 | 28 | 15 | 8 | 0.870 |
| **2** | 25 | 14 | **534** | 19 | 11 | 11 | 0.856 |
| **3** | 16 | 26 | 14 | **417** | 14 | 21 | 0.807 |
| **4** | 8 | 20 | 20 | 26 | **350** | 15 | 0.831 |
| **5** | 25 | 21 | 20 | 15 | 7 | **242** | 0.766 |

The smallest class (5, 9.2% of the data) is the hardest. It is most often confused with classes 0, 1 and 2.

### Experiment log

| Version | Change | Kaggle macro-F1 |
|---|---|---|
| V2 | Earlier ensemble | 0.84806 |
| V3 | Earlier ensemble | 0.84741 |
| V19 | Residual BatchEnsemble family | 0.85322 |
| **V21 (final)** | **+ 32-member `v21_00` model, 6-model blend** | **0.85390** |

**Findings:**
- Residual and whitened models (hold-out 0.840–0.842) beat the plain MLPs (0.834–0.836).
- Gains from small tweaks stayed close to the noise level (±0.006 standard error on the hold-out).

**Tried and left disabled in the final plan:** SAM, SWA/EMA, GCE loss, low-rank adapters, drop-path, GLU/LayerNorm, periodic embeddings, input noise, focal loss and class-bias tuning.

---

## 🚀 Getting Started

### 1. Get the data
Download `train.csv`, `test.csv` and `sample_submission.csv` from the competition's Kaggle page and place them in `dataset/`:

```text
dataset/
├── train.csv
├── test.csv
└── sample_submission.csv
```

### 2. Install
```bash
git clone https://github.com/Banihzn/Tabular-MLP-Ensemble.git
cd Tabular-MLP-Ensemble
pip install -r requirements.txt
```

### 3. Run

| Script | What it does | Time |
|---|---|---|
| `train_fast.py` | Single best model family (16-member BatchEnsemble + Muon) | ~2 min on CPU (`PRESET=hizli`) |
| `train_full.py` | Full 24-network ensemble, writes `submission.csv` | GPU recommended |

```bash
# Quick run with a 15% hold-out and macro-F1 report
PRESET=hizli python train_fast.py

# Full ensemble
python train_full.py
```

On **Kaggle**: enable a GPU accelerator, add the competition dataset as input and run all cells. The data folder is found automatically.

---

## 📚 References

- **TabM**: *Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*, ICLR 2025
- **Muon**: momentum orthogonalized by Newton–Schulz iterations
