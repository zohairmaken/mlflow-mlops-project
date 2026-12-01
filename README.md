<div align="center">

# MLflow MLOps Pipeline

**Experiment tracking, model comparison, and registry promotion for supervised classification.**

MLflow · scikit-learn · Python

</div>

---

## 📌 Overview

A production-style MLOps workflow built on **MLflow**, covering the full experiment lifecycle on a classification task:

1. **Experiment tracking** — every training run logs parameters, metrics, and plot artifacts
2. **Model comparison** — Logistic Regression vs Random Forest, with confusion matrices and a generated comparison report
3. **Model Registry** — the best-performing run is automatically promoted to a versioned registered model

## 🚀 Quick Start

```bash
# 1. Environment
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Train both models and log everything to MLflow
python -m src.models.train_models

# 3. Generate the model comparison report
python -m src.reports.generate_comparison

# 4. Register the best model in the MLflow Model Registry
python -m src.models.register_model

# 5. Explore the tracking UI
mlflow ui    # → http://127.0.0.1:5000
```

## 🧪 What Gets Logged

| Artifact | Logged by |
|---|---|
| Hyperparameters (`C`, `n_estimators`, `max_depth`, ...) | `src/evaluation/metrics_logger.py` |
| Metrics (accuracy, precision, recall, F1) | `src/evaluation/metrics_logger.py` |
| Confusion-matrix & performance plots | `src/visualization/plot_generator.py` → `artifacts/plots/` |
| Serialized models | `src/models/model_logger.py` |
| Comparison report | `src/reports/generate_comparison.py` → `reports/model_comparison.md` |
| Registered model version | `src/models/register_model.py` |

## 📂 Project Structure

```
.
├── notebooks/
│   └── experiment_tracking.ipynb   # Guided walkthrough of the workflow
├── src/
│   ├── data/load_dataset.py       # Dataset loading & 80/20 split
│   ├── models/
│   │   ├── train_models.py        # LR + RF training with MLflow runs
│   │   ├── model_logger.py        # Model logging utilities
│   │   ├── register_model.py      # Best-run → Model Registry
│   │   └── inference.py           # Load & serve the registered model
│   ├── evaluation/metrics_logger.py
│   ├── visualization/plot_generator.py
│   ├── reports/generate_comparison.py
│   ├── validation/payload_validator.py
│   └── utils/                     # MLflow setup & notebook helpers
├── artifacts/plots/               # Confusion matrices, comparison chart
├── reports/model_comparison.md    # Generated evaluation report
└── requirements.txt
```

## 🛠 Tech Stack

`Python 3.9+` · `MLflow` (Tracking + Model Registry) · `scikit-learn` · `pandas` · `matplotlib / seaborn` · `Jupyter`

---

<div align="center">
<sub>Built by <a href="https://github.com/zohairmaken">Zohair Maken</a></sub>
</div>
