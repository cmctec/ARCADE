"""
Clinical Risk Report Generation

Generates comprehensive clinical reports with:
- Patient risk stratification
- Vessel-by-vessel analysis
- Stenosis severity breakdown
- SYNTAX score interpretation
- Visualization of findings
"""

from .generator import ClinicalReportGenerator

__all__ = ["ClinicalReportGenerator"]
