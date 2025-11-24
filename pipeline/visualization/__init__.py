"""
Visualization Module

Dataset-wide result plotting and analysis:
- Performance metrics visualization
- Class distribution plots
- ROC/PR curves
- Confusion matrices
- SYNTAX score distributions
"""

from .plots import ResultsPlotter
from .metrics_dashboard import MetricsDashboard

__all__ = ["ResultsPlotter", "MetricsDashboard"]
