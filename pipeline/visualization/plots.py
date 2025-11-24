"""
Dataset-wide Result Plotting and Analysis

Provides comprehensive visualization for:
- Performance metrics across the dataset
- Class distribution plots
- ROC/PR curves
- Confusion matrices
- SYNTAX score distributions
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, confusion_matrix,
    classification_report
)
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json


class ResultsPlotter:
    """
    Comprehensive visualization suite for dataset-wide results.
    """

    def __init__(self, output_dir: str = "visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")

    def plot_segmentation_performance(
        self,
        results: List[Dict],
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot vessel segmentation performance metrics.

        Args:
            results: List of result dictionaries with mAP scores
            output_path: Optional path to save figure

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Vessel Segmentation Performance', fontsize=16, fontweight='bold')

        # Extract metrics
        maps = [r.get('mAP', 0) for r in results]
        f1_scores = [r.get('F1', 0) for r in results]

        # 1. mAP distribution
        ax = axes[0, 0]
        ax.hist(maps, bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(maps), color='r', linestyle='--', label=f'Mean: {np.mean(maps):.3f}')
        ax.set_xlabel('mAP')
        ax.set_ylabel('Frequency')
        ax.set_title('mAP Distribution Across Dataset')
        ax.legend()

        # 2. Per-class performance
        ax = axes[0, 1]
        if results and 'per_class_ap' in results[0]:
            class_aps = {}
            for r in results:
                for cls, ap in r['per_class_ap'].items():
                    if cls not in class_aps:
                        class_aps[cls] = []
                    class_aps[cls].append(ap)

            classes = list(class_aps.keys())[:10]  # Top 10 classes
            mean_aps = [np.mean(class_aps[c]) for c in classes]
            ax.barh(classes, mean_aps)
            ax.set_xlabel('Average Precision')
            ax.set_title('Per-Class Performance (Top 10)')
            ax.grid(axis='x', alpha=0.3)

        # 3. Box plot of F1 scores
        ax = axes[1, 0]
        ax.boxplot(f1_scores, vert=True)
        ax.set_ylabel('F1 Score')
        ax.set_title('F1 Score Distribution')
        ax.grid(axis='y', alpha=0.3)

        # 4. Performance statistics
        ax = axes[1, 1]
        ax.axis('off')
        stats_text = (
            f"Dataset Statistics:\n\n"
            f"Number of Images: {len(results)}\n"
            f"Mean mAP: {np.mean(maps):.3f} ± {np.std(maps):.3f}\n"
            f"Median mAP: {np.median(maps):.3f}\n"
            f"Mean F1: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}\n"
            f"Best mAP: {np.max(maps):.3f}\n"
            f"Worst mAP: {np.min(maps):.3f}"
        )
        ax.text(0.1, 0.5, stats_text, fontsize=12, va='center',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    def plot_stenosis_detection_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: np.ndarray,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot stenosis detection performance with ROC and PR curves.

        Args:
            y_true: True binary labels
            y_pred: Predicted binary labels
            y_scores: Prediction scores/probabilities
            output_path: Optional path to save figure

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle('Stenosis Detection Performance', fontsize=16, fontweight='bold')

        # 1. ROC curve
        ax = axes[0, 0]
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, 'b-', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend()
        ax.grid(alpha=0.3)

        # 2. Precision-Recall curve
        ax = axes[0, 1]
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)
        ax.plot(recall, precision, 'g-', lw=2, label=f'PR (AUC = {pr_auc:.3f})')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.legend()
        ax.grid(alpha=0.3)

        # 3. Confusion matrix
        ax = axes[1, 0]
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Healthy', 'Stenotic'],
                   yticklabels=['Healthy', 'Stenotic'])
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        ax.set_title('Confusion Matrix')

        # 4. Metrics table
        ax = axes[1, 1]
        ax.axis('off')
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        metrics_text = (
            f"Classification Metrics:\n\n"
            f"Accuracy: {accuracy:.3f}\n"
            f"Precision: {precision:.3f}\n"
            f"Recall: {recall:.3f}\n"
            f"F1 Score: {f1:.3f}\n\n"
            f"ROC AUC: {roc_auc:.3f}\n"
            f"PR AUC: {pr_auc:.3f}\n\n"
            f"Total Samples: {len(y_true)}\n"
            f"Positive Samples: {y_true.sum()}\n"
            f"Negative Samples: {len(y_true) - y_true.sum()}"
        )
        ax.text(0.1, 0.5, metrics_text, fontsize=11, va='center',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    def plot_severity_distribution(
        self,
        severities: np.ndarray,
        predictions: Optional[np.ndarray] = None,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot stenosis severity distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Stenosis Severity Analysis', fontsize=16, fontweight='bold')

        severity_names = ['Healthy', 'Mild', 'Moderate', 'Severe', 'Occluded']

        # True distribution
        ax = axes[0]
        unique, counts = np.unique(severities, return_counts=True)
        colors = ['green', 'yellow', 'orange', 'red', 'purple']
        ax.bar([severity_names[int(u)] for u in unique], counts,
              color=[colors[int(u)] for u in unique], alpha=0.7, edgecolor='black')
        ax.set_ylabel('Frequency')
        ax.set_title('Ground Truth Severity Distribution')
        ax.grid(axis='y', alpha=0.3)

        # Confusion matrix if predictions provided
        if predictions is not None:
            ax = axes[1]
            cm = confusion_matrix(severities, predictions)
            sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', ax=ax,
                       xticklabels=severity_names,
                       yticklabels=severity_names)
            ax.set_ylabel('True Severity')
            ax.set_xlabel('Predicted Severity')
            ax.set_title('Severity Classification Confusion Matrix')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    def plot_syntax_score_distribution(
        self,
        syntax_scores: List[float],
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot SYNTAX score distribution across dataset"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('SYNTAX Score Distribution Analysis', fontsize=16, fontweight='bold')

        scores = np.array(syntax_scores)

        # 1. Histogram
        ax = axes[0, 0]
        ax.hist(scores, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(np.mean(scores), color='r', linestyle='--', label=f'Mean: {np.mean(scores):.1f}')
        ax.axvline(np.median(scores), color='g', linestyle='--', label=f'Median: {np.median(scores):.1f}')
        ax.set_xlabel('SYNTAX Score')
        ax.set_ylabel('Frequency')
        ax.set_title('Score Distribution')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # 2. Risk category pie chart
        ax = axes[0, 1]
        low_risk = (scores <= 22).sum()
        intermediate = ((scores > 22) & (scores <= 32)).sum()
        high_risk = (scores > 32).sum()
        ax.pie([low_risk, intermediate, high_risk],
              labels=['Low Risk', 'Intermediate', 'High Risk'],
              colors=['green', 'yellow', 'red'],
              autopct='%1.1f%%',
              startangle=90)
        ax.set_title('Risk Category Distribution')

        # 3. Box plot
        ax = axes[1, 0]
        ax.boxplot(scores, vert=True, patch_artist=True,
                  boxprops=dict(facecolor='lightblue'))
        ax.set_ylabel('SYNTAX Score')
        ax.set_title('Score Statistics')
        ax.grid(axis='y', alpha=0.3)

        # 4. Statistics
        ax = axes[1, 1]
        ax.axis('off')
        stats_text = (
            f"SYNTAX Score Statistics:\n\n"
            f"Number of Patients: {len(scores)}\n\n"
            f"Mean: {np.mean(scores):.2f}\n"
            f"Median: {np.median(scores):.2f}\n"
            f"Std Dev: {np.std(scores):.2f}\n"
            f"Min: {np.min(scores):.2f}\n"
            f"Max: {np.max(scores):.2f}\n\n"
            f"Risk Distribution:\n"
            f"  Low (≤22): {low_risk} ({low_risk/len(scores)*100:.1f}%)\n"
            f"  Intermediate (23-32): {intermediate} ({intermediate/len(scores)*100:.1f}%)\n"
            f"  High (≥33): {high_risk} ({high_risk/len(scores)*100:.1f}%)"
        )
        ax.text(0.1, 0.5, stats_text, fontsize=11, va='center', family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        stage_name: str,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot training history (loss, metrics over epochs)"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'{stage_name} Training History', fontsize=16, fontweight='bold')

        # Loss curves
        ax = axes[0]
        if 'train_loss' in history:
            ax.plot(history['train_loss'], 'b-', label='Train Loss')
        if 'val_loss' in history:
            ax.plot(history['val_loss'], 'r-', label='Val Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Loss Curves')
        ax.legend()
        ax.grid(alpha=0.3)

        # Metric curves
        ax = axes[1]
        metric_keys = [k for k in history.keys() if 'loss' not in k.lower()]
        for key in metric_keys:
            ax.plot(history[key], label=key)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Metric Value')
        ax.set_title('Performance Metrics')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig
