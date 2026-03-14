"""
Injects Task 2 cells into experiment_tracking.ipynb via JSON manipulation.
Run from the project root directory.
"""
import json, os

NB_PATH = os.path.normpath(
    os.path.join(os.getcwd(), "notebooks", "experiment_tracking.ipynb")
)

with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Update the title cell to mention Task 2 ────────────────────────────────
nb["cells"][0]["source"] = [
    "# MLflow Experiment Tracking\n",
    "\n",
    "**Task 1 \u2014 MLflow Experiment Initialization | Task 2 \u2014 Dataset Loading & Model Training**\n",
    "\n",
    "This notebook covers:\n",
    "- **Task 1**: Initialize an MLflow experiment, start a run, print the Run ID\n",
    "- **Task 2**: Load the Iris dataset (80/20 split), train Logistic Regression & Random Forest inside an MLflow run\n",
    "\n",
    "After executing all cells, view results with:\n",
    "```bash\n",
    "mlflow ui\n",
    "```\n",
    "Then visit [http://127.0.0.1:5000](http://127.0.0.1:5000)",
]

# ── 2. Remove any trailing empty cells ───────────────────────────────────────
nb["cells"] = [c for c in nb["cells"] if c.get("source") != [] and c.get("source") != ""]

# ── 3. Append Task 2 cells ────────────────────────────────────────────────────
task2_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Task 2 \u2014 Dataset Loading & Model Training\n",
            "\n",
            "Load the Iris dataset, split 80/20, then train **Logistic Regression** and **Random Forest** "
            "inside a single MLflow run.",
        ],
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### 7. Load the Iris Dataset"],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.data.load_dataset import load_and_split, to_dataframe\n",
            "\n",
            "X_train, X_test, y_train, y_test, feature_names, target_names = load_and_split(test_size=0.2, random_state=42)\n",
            "\n",
            "print(f\"Training shape : {X_train.shape}\")\n",
            "print(f\"Test shape     : {X_test.shape}\")",
        ],
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### 8. Preview the Training Data"],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "\n",
            "df_train = to_dataframe(X_train, y_train)\n",
            "print(f\"Training set \u2014 {len(df_train)} samples\")\n",
            "df_train.head(10)",
        ],
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 9. Train Models Inside an MLflow Run\n",
            "\n",
            "Calls `train_all_models()` which internally:\n",
            "- Calls `mlflow.set_experiment()` and `mlflow.start_run()`\n",
            "- Trains **Logistic Regression** and **Random Forest**\n",
            "- Logs hyper-parameters, accuracy metrics, and model artifacts\n",
            "- Returns predictions and the trained models",
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.models.train_models import train_all_models, EXPERIMENT_NAME\n",
            "\n",
            "results = train_all_models(\n",
            "    X_train, X_test, y_train, y_test,\n",
            "    experiment_name=EXPERIMENT_NAME,\n",
            ")",
        ],
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### 10. Display Predictions vs True Labels"],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import numpy as np\n",
            "\n",
            "lr_preds = results['lr_predictions']\n",
            "rf_preds = results['rf_predictions']\n",
            "y_true   = results['y_test']\n",
            "\n",
            "comparison = pd.DataFrame({\n",
            "    'True Label'    : y_true,\n",
            "    'LR Prediction' : lr_preds,\n",
            "    'RF Prediction' : rf_preds,\n",
            "    'LR Correct'    : (lr_preds == y_true),\n",
            "    'RF Correct'    : (rf_preds == y_true),\n",
            "})\n",
            "\n",
            "print(f\"Logistic Regression \u2014 {(lr_preds == y_true).sum()}/{len(y_true)} correct\")\n",
            "print(f\"Random Forest       \u2014 {(rf_preds == y_true).sum()}/{len(y_true)} correct\")\n",
            "comparison",
        ],
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 11. Summary\n",
            "\n",
            "The Task 2 MLflow run has been logged. Run the MLflow UI to inspect:\n",
            "- Hyper-parameters for both models\n",
            "- Accuracy metrics (`lr_accuracy`, `rf_accuracy`)\n",
            "- Saved model artifacts\n",
            "\n",
            "```bash\n",
            "mlflow ui\n",
            "```\n",
            "Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) \u2192 **MLflow_Iris_Experiment**.",
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(f\"Task 2 complete.  MLflow Run ID : {results['run_id']}\")\n",
            "print(\"Open http://127.0.0.1:5000 to view logs, metrics, and model artifacts.\")",
        ],
    },
]

nb["cells"].extend(task2_cells)

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Notebook updated successfully: {NB_PATH}")
print(f"Total cells now: {len(nb['cells'])}")
