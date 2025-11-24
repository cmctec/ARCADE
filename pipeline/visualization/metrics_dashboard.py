"""
Interactive Metrics Dashboard

Provides interactive visualizations for comprehensive analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import json


class MetricsDashboard:
    """
    Comprehensive metrics dashboard for the entire pipeline.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir

    def create_summary_dashboard(
        self,
        stage1_results: List[Dict],
        stage2_results: List[Dict],
        syntax_results: List[Dict],
        output_path: str = "dashboard.png",
    ) -> plt.Figure:
        """
        Create a comprehensive dashboard showing all pipeline metrics.

        Args:
            stage1_results: Vessel segmentation results
            stage2_results: Stenosis detection results
            syntax_results: SYNTAX scoring results
            output_path: Path to save dashboard

        Returns:
            Dashboard figure
        """
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle('ARCADE Pipeline Performance Dashboard', fontsize=20, fontweight='bold')

        # Create grid
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # Stage 1 metrics
        self._add_stage1_panel(fig, gs[0, :2], stage1_results)

        # Stage 2 metrics
        self._add_stage2_panel(fig, gs[0, 2:], stage2_results)

        # SYNTAX score distribution
        self._add_syntax_panel(fig, gs[1, :], syntax_results)

        # Summary statistics
        self._add_summary_panel(fig, gs[2, :], stage1_results, stage2_results, syntax_results)

        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        return fig

    def _add_stage1_panel(self, fig, gs, results):
        """Add Stage 1 performance panel"""
        ax = fig.add_subplot(gs)
        maps = [r.get('mAP', 0) for r in results]
        ax.hist(maps, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(np.mean(maps), color='r', linestyle='--', linewidth=2)
        ax.set_title('Stage 1: Vessel Segmentation mAP', fontsize=14, fontweight='bold')
        ax.set_xlabel('mAP')
        ax.set_ylabel('Frequency')
        ax.text(0.02, 0.98, f'Mean mAP: {np.mean(maps):.3f}',
               transform=ax.transAxes, va='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    def _add_stage2_panel(self, fig, gs, results):
        """Add Stage 2 performance panel"""
        ax = fig.add_subplot(gs)
        f1_scores = [r.get('binary_f1', 0) for r in results]
        ax.boxplot(f1_scores, vert=True, patch_artist=True,
                  boxprops=dict(facecolor='lightgreen', alpha=0.7))
        ax.set_title('Stage 2: Stenosis Detection F1', fontsize=14, fontweight='bold')
        ax.set_ylabel('F1 Score')
        ax.grid(axis='y', alpha=0.3)

    def _add_syntax_panel(self, fig, gs, results):
        """Add SYNTAX score panel"""
        ax = fig.add_subplot(gs)
        scores = [r['refined_score'] for r in results]

        # Stacked histogram by risk category
        low = [s for s in scores if s <= 22]
        intermediate = [s for s in scores if 22 < s <= 32]
        high = [s for s in scores if s > 32]

        bins = np.linspace(0, 100, 30)
        ax.hist([low, intermediate, high], bins=bins, stacked=True,
               label=['Low Risk', 'Intermediate', 'High Risk'],
               color=['green', 'yellow', 'red'], alpha=0.7, edgecolor='black')

        ax.set_title('SYNTAX Score Distribution', fontsize=14, fontweight='bold')
        ax.set_xlabel('SYNTAX Score')
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    def _add_summary_panel(self, fig, gs, stage1_results, stage2_results, syntax_results):
        """Add overall summary panel"""
        ax = fig.add_subplot(gs)
        ax.axis('off')

        summary_text = (
            f"PIPELINE PERFORMANCE SUMMARY\n"
            f"{'='*60}\n\n"
            f"Dataset Size: {len(stage1_results)} images\n\n"
            f"Stage 1 - Vessel Segmentation:\n"
            f"  Mean mAP: {np.mean([r.get('mAP', 0) for r in stage1_results]):.3f}\n"
            f"  Mean F1: {np.mean([r.get('F1', 0) for r in stage1_results]):.3f}\n\n"
            f"Stage 2 - Stenosis Detection:\n"
            f"  Binary F1: {np.mean([r.get('binary_f1', 0) for r in stage2_results]):.3f}\n"
            f"  Severity F1: {np.mean([r.get('severity_f1_macro', 0) for r in stage2_results]):.3f}\n\n"
            f"Stage 3 - SYNTAX Scoring:\n"
            f"  Mean Score: {np.mean([r['refined_score'] for r in syntax_results]):.2f}\n"
            f"  Low Risk: {sum(1 for r in syntax_results if r['refined_score'] <= 22)} patients\n"
            f"  Intermediate: {sum(1 for r in syntax_results if 22 < r['refined_score'] <= 32)} patients\n"
            f"  High Risk: {sum(1 for r in syntax_results if r['refined_score'] > 32)} patients\n"
        )

        ax.text(0.5, 0.5, summary_text, fontsize=12, va='center', ha='center',
               family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
