# Custom scikit-learn transformer & estimator

Objectives of this project:

0. Identify a public dataset for a prediction/classification task
1. Create custom transformers using scikit-learn
2. Process data using scikit-learn pipelines
3. Build a custom estimator
4. Export the model on a simple flask app
---

## Why This Matters & What I'd Do Differently Today

- **Why this matters**: Most training-serving skew in tabular ML happens when feature preprocessing lives in ad-hoc notebook cells instead of inside the serialized `Pipeline`. Implementing `BaseEstimator` + `TransformerMixin` keeps feature logic testable, cross-validation safe (no leakage across folds), and deployable as a single artifact.
- **What I'd do differently today**:
  - Use scikit-learn's `ColumnTransformer`, `set_output(transform="pandas")`, and `check_estimator` to validate custom transformers automatically.
  - Replace the minimal Flask wrapper with FastAPI + Pydantic schemas for input validation and OpenAPI docs, and serialize models with `skops` or `ONNX` instead of raw `pickle`.
  - Package the custom transformer module as an installable Python package with unit tests so training and serving import the exact same code.
