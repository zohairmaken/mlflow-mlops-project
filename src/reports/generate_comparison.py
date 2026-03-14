"""
src/reports/generate_comparison.py
-----------------------------------
Generates a Markdown model comparison report from MLflow run data.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import mlflow
from mlflow.tracking import MlflowClient
from datetime import datetime


def generate_comparison_report(experiment_name: str = "MLflow_Iris_Experiment",
                               output_path: str = "reports/model_comparison.md"):
    """
    Query MLflow for all runs in the experiment and generate a Markdown report.
    Returns a dict with the best model info.
    """
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    runs = client.search_runs(
        [exp.experiment_id],
        order_by=["attributes.start_time ASC"]
    )

    # Collect metrics for each model run, deduplicated by run name (keep best accuracy)
    model_map = {}
    for r in runs:
        run_name = r.data.tags.get("mlflow.runName", r.info.run_id)
        metrics = r.data.metrics
        params = r.data.params
        if not metrics:
            continue
        # Keep highest accuracy per model name
        if run_name not in model_map or metrics.get("accuracy", 0) > model_map[run_name]["metrics"].get("accuracy", 0):
            model_map[run_name] = {
                "name": run_name,
                "run_id": r.info.run_id,
                "metrics": metrics,
                "params": params
            }
    model_results = list(model_map.values())

    if not model_results:
        raise ValueError("No runs with metrics found in experiment.")

    # Find best model by accuracy
    best = max(model_results, key=lambda x: x["metrics"].get("accuracy", 0))

    # --- Markdown Report ---
    lines = [
        "# Model Run Comparison Report",
        f"\n_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "\n---",
        "\n## 1. Experiment Description",
        f"\n- **Experiment Name**: `{experiment_name}`",
        "- **Dataset**: Iris (sklearn built-in) — 150 samples, 4 features, 3 classes",
        "- **Split**: 80% training / 20% test",
        "- **Framework**: scikit-learn + MLflow 3+",
        "\n## 2. Models Evaluated",
        "\n| # | Model | Key Parameters |",
        "|---|-------|----------------|",
    ]

    for i, r in enumerate(model_results, 1):
        params_str = ", ".join(f"`{k}={v}`" for k, v in r["params"].items() if k in ["C", "max_iter", "n_estimators", "max_depth"])
        lines.append(f"| {i} | **{r['name']}** | {params_str} |")

    lines += [
        "\n## 3. Performance Metrics",
        "\n| Model | Accuracy | F1 Score | Precision | Recall |",
        "|-------|----------|----------|-----------|--------|",
    ]

    for r in model_results:
        m = r["metrics"]
        acc  = f"{m.get('accuracy', 0):.4f}"
        f1   = f"{m.get('f1_score', m.get('f1', 0)):.4f}"
        prec = f"{m.get('precision', 0):.4f}"
        rec  = f"{m.get('recall', 0):.4f}"
        lines.append(f"| **{r['name']}** | {acc} | {f1} | {prec} | {rec} |")

    lines += [
        "\n## 4. Best Performing Model",
        f"\n**Winner: `{best['name']}`**",
        f"\n- **Determining Metric**: Accuracy = `{best['metrics'].get('accuracy', 0):.4f}`",
        f"- **Run ID**: `{best['run_id']}`",
        "\n### Why Accuracy?",
        "Accuracy provides the most direct measure of overall classification performance on a balanced dataset like Iris. It gives equal weight to all classes, making it the primary selection criterion.",
        "\n## 5. Summary",
        "\nBoth models performed well. The best-performing model was selected by highest accuracy on the held-out test set and is registered in the MLflow Model Registry as **`MLflow_Iris_Classifier`**.",
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[Report] Saved to: {output_path}")
    print(f"[Report] Best Model: {best['name']} (Accuracy={best['metrics'].get('accuracy', 0):.4f})")
    return best


if __name__ == "__main__":
    generate_comparison_report()
