"""
src/visualization/plot_generator.py
----------------------------------
Visualization module for generating and saving plots.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix
import os


def plot_confusion_matrix(y_true, y_pred, target_names, title, save_path):
    """
    Generate and save a confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[Plot] Saved confusion matrix to {save_path}")


def plot_model_performance(metrics_list, model_names, save_path):
    """
    Generate and save a bar chart comparing multiple models' metrics.
    
    metrics_list: list of dicts with keys like 'accuracy', 'f1_score', etc.
    """
    df = pd.DataFrame(metrics_list, index=model_names)
    
    # Plotting
    df.plot(kind='bar', figsize=(10, 6))
    plt.title('Model Performance Comparison')
    plt.ylabel('Score')
    plt.ylim(0, 1.1)
    plt.xticks(rotation=0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[Plot] Saved model comparison to {save_path}")
