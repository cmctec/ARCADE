"""
Clinical Risk Report Generator

Generates comprehensive clinical reports from pipeline outputs including:
- Patient risk stratification
- Vessel-by-vessel analysis
- Stenosis severity breakdown
- SYNTAX score interpretation
- Treatment recommendations
- Visualization of findings
"""

import json
import cv2
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


class ClinicalReportGenerator:
    """
    Generate comprehensive clinical reports for coronary artery analysis.
    """

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        patient_id: str,
        image: np.ndarray,
        stage1_results: Dict,
        stage2_results: Dict,
        syntax_results: Dict,
        patient_info: Optional[Dict] = None,
        output_format: str = "pdf",  # "pdf", "html", "json"
    ) -> str:
        """
        Generate complete clinical report.

        Args:
            patient_id: Patient identifier
            image: Original coronary angiography image
            stage1_results: Vessel segmentation results
            stage2_results: Stenosis detection results
            syntax_results: SYNTAX scoring results
            patient_info: Optional patient demographics/clinical data
            output_format: Output format ("pdf", "html", "json")

        Returns:
            Path to generated report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"report_{patient_id}_{timestamp}"

        if output_format == "pdf":
            output_path = self.output_dir / f"{base_filename}.pdf"
            self._generate_pdf_report(
                output_path, patient_id, image,
                stage1_results, stage2_results, syntax_results, patient_info
            )
        elif output_format == "html":
            output_path = self.output_dir / f"{base_filename}.html"
            self._generate_html_report(
                output_path, patient_id, image,
                stage1_results, stage2_results, syntax_results, patient_info
            )
        elif output_format == "json":
            output_path = self.output_dir / f"{base_filename}.json"
            self._generate_json_report(
                output_path, patient_id,
                stage1_results, stage2_results, syntax_results, patient_info
            )
        else:
            raise ValueError(f"Unsupported format: {output_format}")

        return str(output_path)

    def _generate_pdf_report(
        self,
        output_path: Path,
        patient_id: str,
        image: np.ndarray,
        stage1_results: Dict,
        stage2_results: Dict,
        syntax_results: Dict,
        patient_info: Optional[Dict],
    ):
        """Generate PDF report"""
        with PdfPages(output_path) as pdf:
            # Page 1: Summary and Risk Stratification
            fig = plt.figure(figsize=(8.5, 11))
            self._add_summary_page(fig, patient_id, syntax_results, patient_info)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()

            # Page 2: Vessel Segmentation Visualization
            fig = plt.figure(figsize=(8.5, 11))
            self._add_vessel_visualization(fig, image, stage1_results, stage2_results)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()

            # Page 3: Lesion Details
            fig = plt.figure(figsize=(8.5, 11))
            self._add_lesion_details(fig, syntax_results)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()

            # Metadata
            d = pdf.infodict()
            d['Title'] = f'Coronary Artery Analysis Report - {patient_id}'
            d['Author'] = 'ARCADE Pipeline'
            d['Subject'] = 'Automated Coronary Artery Disease Assessment'
            d['CreationDate'] = datetime.now()

    def _add_summary_page(
        self,
        fig: plt.Figure,
        patient_id: str,
        syntax_results: Dict,
        patient_info: Optional[Dict],
    ):
        """Add summary page to report"""
        fig.suptitle(f"Coronary Artery Analysis Report\nPatient ID: {patient_id}",
                    fontsize=16, fontweight='bold')

        # Patient information
        ax = fig.add_subplot(4, 1, 1)
        ax.axis('off')
        info_text = f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        if patient_info:
            info_text += f"Age: {patient_info.get('age', 'N/A')}\n"
            info_text += f"Sex: {patient_info.get('sex', 'N/A')}\n"
        ax.text(0, 0.5, info_text, fontsize=12, va='center')

        # SYNTAX Score and Risk
        risk_info = syntax_results['risk_stratification']
        ax = fig.add_subplot(4, 1, 2)
        ax.axis('off')
        score_text = (
            f"SYNTAX SCORE: {syntax_results['refined_score']:.1f}\n\n"
            f"Risk Category: {risk_info['risk_category']}\n"
            f"Mortality Risk: {risk_info['mortality_risk']}\n\n"
            f"Clinical Recommendation:\n{risk_info['recommendation']}"
        )
        ax.text(0, 0.5, score_text, fontsize=12, va='center',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # Risk gauge
        ax = fig.add_subplot(4, 1, 3)
        score = syntax_results['refined_score']
        ax.barh([0], [22], left=[0], color='green', alpha=0.5, label='Low Risk')
        ax.barh([0], [10], left=[22], color='yellow', alpha=0.5, label='Intermediate')
        ax.barh([0], [68], left=[32], color='red', alpha=0.5, label='High Risk')
        ax.plot([score, score], [-0.5, 0.5], 'k-', linewidth=3, label=f'Score: {score:.1f}')
        ax.set_xlim(0, 100)
        ax.set_ylim(-1, 1)
        ax.set_xlabel('SYNTAX Score', fontsize=12)
        ax.set_yticks([])
        ax.legend(loc='upper right')
        ax.set_title('Risk Stratification', fontsize=14, fontweight='bold')

        # Summary statistics
        ax = fig.add_subplot(4, 1, 4)
        ax.axis('off')
        stats_text = (
            f"Number of Lesions: {syntax_results['num_lesions']}\n"
            f"Total Occlusions: {syntax_results['component_scores']['num_total_occlusions']}\n"
            f"Bifurcation Lesions: {syntax_results['component_scores']['num_bifurcations']}\n"
            f"Trifurcation Lesions: {syntax_results['component_scores']['num_trifurcations']}"
        )
        ax.text(0, 0.5, stats_text, fontsize=11, va='center')

    def _add_vessel_visualization(
        self,
        fig: plt.Figure,
        image: np.ndarray,
        stage1_results: Dict,
        stage2_results: Dict,
    ):
        """Add vessel visualization page"""
        fig.suptitle("Vessel Segmentation and Stenosis Detection", fontsize=14, fontweight='bold')

        # Original image
        ax = fig.add_subplot(2, 1, 1)
        ax.imshow(image, cmap='gray')
        ax.set_title('Original Angiography Image')
        ax.axis('off')

        # Segmentation overlay
        ax = fig.add_subplot(2, 1, 2)
        vis = self._create_overlay_visualization(image, stage1_results, stage2_results)
        ax.imshow(vis)
        ax.set_title('Detected Vessels and Stenosis')
        ax.axis('off')

    def _add_lesion_details(self, fig: plt.Figure, syntax_results: Dict):
        """Add lesion details page"""
        fig.suptitle("Lesion-by-Lesion Analysis", fontsize=14, fontweight='bold')

        lesion_details = syntax_results['lesion_details']
        if not lesion_details:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, 'No significant lesions detected',
                   ha='center', va='center', fontsize=14)
            ax.axis('off')
            return

        # Table of lesions
        ax = fig.add_subplot(1, 1, 1)
        ax.axis('tight')
        ax.axis('off')

        table_data = [['#', 'Vessel', 'Severity', 'Length (mm)', 'Score', 'Features']]
        for lesion in lesion_details:
            features = []
            if lesion['characteristics']['total_occlusion']:
                features.append('TO')
            if lesion['characteristics']['bifurcation']:
                features.append('Bif')
            if lesion['characteristics']['trifurcation']:
                features.append('Trif')

            table_data.append([
                str(lesion['index'] + 1),
                lesion['vessel_segment'],
                lesion['severity_name'],
                f"{lesion['length_mm']:.1f}",
                f"{lesion['score_contribution']:.1f}",
                ', '.join(features) if features else '-'
            ])

        table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                        colWidths=[0.05, 0.2, 0.15, 0.15, 0.1, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        # Header formatting
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')

    def _create_overlay_visualization(
        self,
        image: np.ndarray,
        stage1_results: Dict,
        stage2_results: Dict,
    ) -> np.ndarray:
        """Create visualization with vessel and stenosis overlays"""
        if len(image.shape) == 2:
            vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            vis = image.copy()

        severity_colors = {
            0: (0, 255, 0),    # Healthy - Green
            1: (0, 255, 255),  # Mild - Yellow
            2: (0, 165, 255),  # Moderate - Orange
            3: (0, 0, 255),    # Severe - Red
            4: (128, 0, 128),  # Occluded - Purple
        }

        masks = stage1_results.get('masks', [])
        stenotic_flags = stage2_results.get('is_stenotic', [])
        severities = stage2_results.get('severity_classes', [])

        for i, mask in enumerate(masks):
            if i < len(stenotic_flags) and stenotic_flags[i]:
                severity = severities[i] if i < len(severities) else 0
                color = severity_colors.get(severity, (255, 255, 255))

                overlay = np.zeros_like(vis)
                overlay[mask > 0.5] = color
                vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

        return vis

    def _generate_json_report(
        self,
        output_path: Path,
        patient_id: str,
        stage1_results: Dict,
        stage2_results: Dict,
        syntax_results: Dict,
        patient_info: Optional[Dict],
    ):
        """Generate JSON report"""
        report = {
            'patient_id': patient_id,
            'timestamp': datetime.now().isoformat(),
            'patient_info': patient_info or {},
            'results': {
                'vessel_segmentation': {
                    'num_segments': len(stage1_results.get('labels', [])),
                    'detected_classes': stage1_results.get('labels', []).tolist() if hasattr(stage1_results.get('labels', []), 'tolist') else stage1_results.get('labels', []),
                },
                'stenosis_detection': {
                    'num_stenotic': sum(stage2_results.get('is_stenotic', [])),
                    'severity_distribution': dict(zip(*np.unique(stage2_results.get('severity_classes', []), return_counts=True))),
                },
                'syntax_score': syntax_results,
            }
        }

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

    def _generate_html_report(
        self,
        output_path: Path,
        patient_id: str,
        image: np.ndarray,
        stage1_results: Dict,
        stage2_results: Dict,
        syntax_results: Dict,
        patient_info: Optional[Dict],
    ):
        """Generate HTML report"""
        risk_info = syntax_results['risk_stratification']

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Coronary Artery Analysis Report - {patient_id}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #333; }}
                .risk-high {{ color: red; font-weight: bold; }}
                .risk-intermediate {{ color: orange; font-weight: bold; }}
                .risk-low {{ color: green; font-weight: bold; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background-color: #4CAF50; color: white; }}
                .summary-box {{ background-color: #f9f9f9; padding: 20px; border-radius: 5px; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <h1>Coronary Artery Analysis Report</h1>
            <div class="summary-box">
                <h2>Patient Information</h2>
                <p><strong>Patient ID:</strong> {patient_id}</p>
                <p><strong>Report Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>

            <div class="summary-box">
                <h2>SYNTAX Score: {syntax_results['refined_score']:.1f}</h2>
                <p class="risk-{risk_info['risk_category'].lower().replace(' ', '-')}">
                    Risk Category: {risk_info['risk_category']}
                </p>
                <p><strong>Recommendation:</strong> {risk_info['recommendation']}</p>
            </div>

            <h2>Lesion Details</h2>
            <table>
                <tr>
                    <th>#</th><th>Vessel</th><th>Severity</th><th>Length (mm)</th><th>Score</th>
                </tr>
        """

        for lesion in syntax_results['lesion_details']:
            html_content += f"""
                <tr>
                    <td>{lesion['index'] + 1}</td>
                    <td>{lesion['vessel_segment']}</td>
                    <td>{lesion['severity_name']}</td>
                    <td>{lesion['length_mm']:.1f}</td>
                    <td>{lesion['score_contribution']:.1f}</td>
                </tr>
            """

        html_content += """
            </table>
        </body>
        </html>
        """

        with open(output_path, 'w') as f:
            f.write(html_content)
