"""
Utility functions for Stage 3: SYNTAX Scoring

Includes:
- Visualization of SYNTAX score components
- Export to clinical formats
- Statistical analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import json
from pathlib import Path


def visualize_syntax_breakdown(
    syntax_results: Dict,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
) -> plt.Figure:
    """
    Visualize SYNTAX score breakdown by vessel and lesion.

    Args:
        syntax_results: Results from SYNTAXScorer.compute_score()
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f"SYNTAX Score Analysis: {syntax_results['refined_score']:.1f}", fontsize=16)

    # 1. Vessel-wise score contribution
    ax = axes[0, 0]
    vessel_scores = syntax_results['component_scores']['vessel_scores']
    if vessel_scores:
        vessels = list(vessel_scores.keys())
        scores = list(vessel_scores.values())
        ax.barh(vessels, scores)
        ax.set_xlabel('Score Contribution')
        ax.set_title('Score by Vessel Segment')
        ax.grid(axis='x', alpha=0.3)

    # 2. Lesion characteristics pie chart
    ax = axes[0, 1]
    component_scores = syntax_results['component_scores']
    char_data = {
        'Total Occlusions': component_scores['num_total_occlusions'],
        'Bifurcations': component_scores['num_bifurcations'],
        'Trifurcations': component_scores['num_trifurcations'],
        'Other Lesions': component_scores['num_lesions'] - component_scores['num_total_occlusions'],
    }
    char_data = {k: v for k, v in char_data.items() if v > 0}
    if char_data:
        ax.pie(char_data.values(), labels=char_data.keys(), autopct='%1.1f%%')
    ax.set_title('Lesion Characteristics')

    # 3. Risk stratification gauge
    ax = axes[1, 0]
    score = syntax_results['refined_score']
    risk_info = syntax_results['risk_stratification']

    # Draw risk zones
    ax.barh([0], [22], left=[0], color='green', alpha=0.3, label='Low Risk')
    ax.barh([0], [10], left=[22], color='yellow', alpha=0.3, label='Intermediate')
    ax.barh([0], [68], left=[32], color='red', alpha=0.3, label='High Risk')

    # Draw score marker
    ax.barh([0], [1], left=[score], color='black', height=0.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 1)
    ax.set_xlabel('SYNTAX Score')
    ax.set_title(f"Risk Category: {risk_info['risk_category']}")
    ax.set_yticks([])
    ax.legend(loc='upper right')

    # 4. Individual lesion scores
    ax = axes[1, 1]
    lesion_details = syntax_results['lesion_details']
    if lesion_details:
        lesion_names = [f"{l['vessel_segment'][:6]}" for l in lesion_details]
        lesion_scores = [l['score_contribution'] for l in lesion_details]
        colors = ['red' if l['characteristics']['total_occlusion'] else 'orange'
                  for l in lesion_details]
        ax.bar(range(len(lesion_names)), lesion_scores, color=colors)
        ax.set_xticks(range(len(lesion_names)))
        ax.set_xticklabels(lesion_names, rotation=45, ha='right')
        ax.set_ylabel('Score Contribution')
        ax.set_title('Individual Lesion Scores')
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def export_to_clinical_report(
    syntax_results: Dict,
    output_path: str,
    format: str = 'json',
) -> None:
    """
    Export SYNTAX results to clinical report format.

    Args:
        syntax_results: Results from SYNTAXScorer
        output_path: Output file path
        format: 'json', 'txt', or 'csv'
    """
    if format == 'json':
        with open(output_path, 'w') as f:
            json.dump(syntax_results, f, indent=2, default=str)

    elif format == 'txt':
        with open(output_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("SYNTAX SCORE CLINICAL REPORT\n")
            f.write("=" * 60 + "\n\n")

            # Overall score
            f.write(f"SYNTAX Score: {syntax_results['refined_score']:.1f}\n")
            f.write(f"Anatomical Score: {syntax_results['anatomical_score']:.1f}\n\n")

            # Risk stratification
            risk_info = syntax_results['risk_stratification']
            f.write(f"Risk Category: {risk_info['risk_category']}\n")
            f.write(f"Mortality Risk: {risk_info['mortality_risk']}\n")
            f.write(f"Recommendation: {risk_info['recommendation']}\n\n")

            # Lesion details
            f.write("LESION DETAILS:\n")
            f.write("-" * 60 + "\n")
            for lesion in syntax_results['lesion_details']:
                f.write(f"\nLesion {lesion['index'] + 1}:\n")
                f.write(f"  Vessel: {lesion['vessel_segment']}\n")
                f.write(f"  Severity: {lesion['severity_name']}\n")
                f.write(f"  Length: {lesion['length_mm']:.1f} mm\n")
                f.write(f"  Score Contribution: {lesion['score_contribution']:.1f}\n")

                char = lesion['characteristics']
                if any(char.values()):
                    f.write("  Characteristics: ")
                    char_list = [k for k, v in char.items() if v]
                    f.write(", ".join(char_list) + "\n")

            # SYNTAX II if available
            if syntax_results.get('syntax_ii_results'):
                f.write("\n" + "=" * 60 + "\n")
                f.write("SYNTAX II SCORE (with clinical factors)\n")
                f.write("=" * 60 + "\n")
                syntax_ii = syntax_results['syntax_ii_results']
                f.write(f"SYNTAX II Score: {syntax_ii['syntax_ii_score']:.1f}\n")
                f.write(f"Clinical Adjustment: +{syntax_ii['clinical_adjustment']:.1f}\n")


def compare_scores(
    scores_list: List[Dict],
    labels: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Compare SYNTAX scores across multiple patients or time points.

    Args:
        scores_list: List of SYNTAX score results
        labels: Optional labels for each score

    Returns:
        Comparison figure
    """
    if labels is None:
        labels = [f"Patient {i+1}" for i in range(len(scores_list))]

    scores = [s['refined_score'] for s in scores_list]
    risk_categories = [s['risk_stratification']['risk_category'] for s in scores_list]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart of scores
    ax = axes[0]
    colors = ['green' if s <= 22 else 'yellow' if s <= 32 else 'red' for s in scores]
    ax.bar(labels, scores, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(y=22, color='green', linestyle='--', label='Low/Intermediate threshold')
    ax.axhline(y=32, color='red', linestyle='--', label='Intermediate/High threshold')
    ax.set_ylabel('SYNTAX Score')
    ax.set_title('SYNTAX Score Comparison')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Risk category distribution
    ax = axes[1]
    risk_counts = {}
    for cat in risk_categories:
        risk_counts[cat] = risk_counts.get(cat, 0) + 1
    ax.pie(risk_counts.values(), labels=risk_counts.keys(), autopct='%1.1f%%')
    ax.set_title('Risk Category Distribution')

    plt.tight_layout()
    return fig


def compute_statistics(scores_list: List[Dict]) -> Dict[str, float]:
    """
    Compute statistical summary of SYNTAX scores.

    Args:
        scores_list: List of SYNTAX score results

    Returns:
        Dictionary of statistics
    """
    scores = [s['refined_score'] for s in scores_list]
    num_lesions = [s['num_lesions'] for s in scores_list]

    return {
        'mean_score': np.mean(scores),
        'median_score': np.median(scores),
        'std_score': np.std(scores),
        'min_score': np.min(scores),
        'max_score': np.max(scores),
        'mean_num_lesions': np.mean(num_lesions),
        'low_risk_pct': np.mean([s <= 22 for s in scores]) * 100,
        'intermediate_risk_pct': np.mean([22 < s <= 32 for s in scores]) * 100,
        'high_risk_pct': np.mean([s > 32 for s in scores]) * 100,
    }
