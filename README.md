# MLflow MLOps Project

A production-style Machine Learning project using **MLflow** for experiment tracking with the classic Iris dataset.

---

## Project Structure

```
mlflow-mlops-project/
│
├── data/                          # Raw and processed datasets
├── notebooks/
│   └── experiment_tracking.ipynb  # Main experiment notebook
├── src/
│   └── utils/
│       └── mlflow_setup.py        # MLflow experiment initialization module
├── mlruns/                        # Auto-generated MLflow tracking directory
├── requirements.txt               # Project dependencies
└── README.md
```

---

## Setup & Installation

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Experiment

### Option A: Run the Jupyter Notebook

```bash
jupyter notebook notebooks/experiment_tracking.ipynb
```

Run all cells. The **Run ID** will be printed in the output.

### Option B: Run the setup module directly

```bash
python src/utils/mlflow_setup.py
```

---

## Starting the MLflow UI

After running the experiment, launch the MLflow tracking UI:

```bash
mlflow ui
```

Then open your browser and navigate to:

```
http://127.0.0.1:5000
```

You will see the **MLflow_Iris_Experiment** experiment with all logged runs.

---

## Key MLflow Functions Used

| Function | Purpose |
|---|---|
| `mlflow.set_experiment()` | Creates or sets the active experiment |
| `mlflow.start_run()` | Starts a new MLflow run |
| `run.info.run_id` | Retrieves the unique Run ID |

---

## Expected Output

- ✅ Run ID printed to console
- ✅ Experiment `MLflow_Iris_Experiment` visible in MLflow UI at `http://127.0.0.1:5000`
