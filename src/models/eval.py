"""
Evaluation utilities for computing metrics and generating visualizations.
"""

import numpy as np
from typing import Tuple, Dict, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)

from src.utils import setup_logging

logger = setup_logging()


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (for AUC)
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="binary", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="binary", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="binary", zero_division=0),
    }
    
    if y_proba is not None:
        try:
            metrics["auc_roc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["auc_roc"] = 0.0
            logger.warning("Could not compute AUC-ROC (possibly only one class present)")
    
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Optional[Path] = None,
    title: str = "Confusion Matrix",
) -> None:
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_path: Optional path to save figure
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
    )
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title(title)
    plt.tight_layout()
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved confusion matrix to {output_path}")
    
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Optional[Path] = None,
    title: str = "ROC Curve",
) -> None:
    """
    Plot and save ROC curve.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        output_path: Optional path to save figure
        title: Plot title
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved ROC curve to {output_path}")
    
    plt.close()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Optional[Path] = None,
    title: str = "Precision-Recall Curve",
) -> None:
    """
    Plot and save precision-recall curve.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        output_path: Optional path to save figure
        title: Plot title
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved precision-recall curve to {output_path}")
    
    plt.close()


def generate_evaluation_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    output_dir: Path,
    model_name: str = "model",
) -> Dict[str, float]:
    """
    Generate comprehensive evaluation report with metrics and visualizations.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        output_dir: Directory to save reports
        model_name: Name of the model
    
    Returns:
        Dictionary of computed metrics
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, y_proba)
    
    # Print classification report
    logger.info(f"\nClassification Report for {model_name}:")
    logger.info(classification_report(y_true, y_pred, target_names=["Real", "Fake"]))
    
    # Save metrics to file
    import json
    metrics_path = output_dir / f"{model_name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Generate visualizations
    plot_confusion_matrix(
        y_true,
        y_pred,
        output_path=output_dir / f"{model_name}_confusion_matrix.png",
        title=f"Confusion Matrix - {model_name}",
    )
    
    if y_proba is not None:
        plot_roc_curve(
            y_true,
            y_proba,
            output_path=output_dir / f"{model_name}_roc_curve.png",
            title=f"ROC Curve - {model_name}",
        )
        
        plot_precision_recall_curve(
            y_true,
            y_proba,
            output_path=output_dir / f"{model_name}_pr_curve.png",
            title=f"Precision-Recall Curve - {model_name}",
        )
    
    return metrics

