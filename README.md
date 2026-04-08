# Residual Interpretable Sequence Modeling with Logistic-LSTM Decomposition (HRLS)

This repository implements a hybrid sequence model that combines an interpretable linear baseline with a temporal neural network using a residual formulation.

## Motivation

In many real-world tasks, there is a trade-off between:
- Interpretable models (e.g., logistic regression)
- High-capacity temporal models (e.g., LSTMs, Transformers)

This project explores whether we can:
> Preserve interpretability while still modeling temporal dynamics.

## Key Idea

We decompose prediction into two parts:

z = LR(x) + σ(α) · RES(x₁:T)

- **LR(x)** → interpretable baseline (logistic regression)
- **RES(x₁:T)** → temporal correction from LSTM
- **σ(α)** → learned scalar controlling contribution of the residual

This ensures:
- The baseline remains always visible and interpretable
- The temporal model acts only as a bounded correction

## Architecture

### 1. Baseline Model
- Logistic regression on cumulative features

### 2. Temporal Model
- LSTM processes sequential inputs
- Final hidden state produces residual logits

### 3. Residual Combination
- Learnable scalar α passed through sigmoid
- Controls how much temporal signal influences prediction

### 4. Hierarchical Extension
- Stage 1: predict coarse category
- Stage 2: predict fine-grained class using augmented input

## Evaluation

- Dataset: 246k samples, 700+ classes
- Accuracy: **86.3%**
- Comparable to Transformer-based models

Hierarchical modeling improves performance significantly over direct prediction.

## Interpretability

- Logistic regression provides transparent baseline
- σ(α) reveals reliance on temporal vs static information
- Feature importance analyzed via gradients

### TER Metric (Proposed)

We introduce **Temporal Explanation Robustness (TER)**:
- Measures correlation between feature importance and performance drop when features are removed
- Evaluates whether explanations are faithful to model behavior

## Limitations

- Temporal sequences are synthetically constructed (not real timestamps)
- May not reflect real-world temporal irregularities
- Residual component (LSTM) remains partially opaque

## Future Work

- Validate on real sequential datasets
- Extend to irregular time intervals
- Explore simpler temporal alternatives (e.g., attention or convolution)

## Reference

Presented at NeurIPS WiML Workshop (2025)
Published in IEEE
