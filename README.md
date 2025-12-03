# HRLS: Interpretable Temporal Prediction for Clinical Decision Support

[![Conference](https://img.shields.io/badge/NeurIPS_WiML-2025-blue)](https://wimlworkshop.org/)
[![Conference](https://img.shields.io/badge/IEEE_Global_AI_Summit-2025-green)](https://ieee.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Paper Title:** HRLS: Interpretable Temporal Prediction for Clinical Decision Support
> **Authors:** [Harika Mahapatra]
> **Acceptance:** Accepted for presentation at the **NeurIPS Women in Machine Learning (WiML) Workshop 2025** and proceedings of the **IEEE Global AI Summit 2025**.

## Abstract
Clinical decision support systems often face a trade-off between predictive performance and model transparency. While deep learning models (like LSTMs) offer high accuracy, their "black-box" nature hinders clinician trust.

**HRLS (Hybrid Residual Learning System)** addresses this by introducing a statistically grounded, interpretable-by-design architecture. It combines a sparse Logistic Regression baseline with a residual LSTM component, mediated by a learnable gating mechanism. This allows the model to remain transparent for the majority of "easy" diagnoses while dynamically leveraging complex non-linear paths only when necessary.

##  Architecture

The model architecture enforces interpretability through two key mechanisms:

1.  **Hybrid Gating:** A learnable parameter $\lambda \in [0, 1]$ determines the contribution of the interpretable branch vs. the complex branch for each input $x$.
    $$\hat{y} = \lambda(x) \cdot f_{linear}(x) + (1 - \lambda(x)) \cdot f_{LSTM}(x)$$
2.  **Sparsity Constraints:** We apply **L1 Regularization** specifically to the linear branch weights during training, ensuring that the "interpretable" path relies on a minimal set of distinct clinical features.

## Key Features
* **Dynamic Complexity:** The model automatically defaults to simple linear logic for clear-cut cases and activates the LSTM only for high-entropy inputs.
* **Audit Trail:** Clinicians can inspect the gating value $\lambda$ to understand if a decision was made based on simple symptoms or complex temporal patterns.
* **Sparsity:** Enforced feature selection via Lasso regularization on the linear head.

##  Usage

To replicate the experiments:

1. **Install dependencies:**
   ```bash
   pip install torch numpy pandas scikit-learn
