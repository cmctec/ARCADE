"""
Main Pipeline Orchestrator

Coordinates the entire multi-stage coronary artery analysis pipeline:
1. Stage 1: Vessel Segmentation & Classification (Mask R-CNN/YOLACT)
2. Stage 2: Stenosis Detection & Severity Grading (EfficientNet-B4)
3. Stage 3: SYNTAX Scoring (Rule-based + Learned weights)
4. Clinical Report Generation
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
import torch
import json

from config import PipelineConfig
from stage1_vessel_segmentation.inference import VesselSegmentationInference
from stage2_stenosis_detection.inference import StenosisInference
from stage3_syntax_scoring.scorer import SYNTAXScorer
from report.generator import ClinicalReportGenerator
from visualization.plots import ResultsPlotter


class ARCADEPipeline:
    """
    Main pipeline orchestrator for the ARCADE coronary artery analysis system.

    Coordinates all stages from raw angiography images to clinical reports.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        stage1_checkpoint: Optional[str] = None,
        stage2_checkpoint: Optional[str] = None,
        stage3_checkpoint: Optional[str] = None,
    ):
        """
        Initialize the pipeline.

        Args:
            config: Pipeline configuration
            stage1_checkpoint: Path to Stage 1 model checkpoint
            stage2_checkpoint: Path to Stage 2 model checkpoint
            stage3_checkpoint: Path to Stage 3 learned weights checkpoint
        """
        self.config = config or PipelineConfig()

        # Setup logging
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        # Initialize inference engines for each stage
        self.logger.info("Initializing pipeline stages...")

        # Stage 1: Vessel Segmentation
        if stage1_checkpoint:
            self.logger.info(f"Loading Stage 1 model from {stage1_checkpoint}")
            self.stage1 = VesselSegmentationInference(stage1_checkpoint, self.config)
        else:
            self.logger.warning("No Stage 1 checkpoint provided")
            self.stage1 = None

        # Stage 2: Stenosis Detection
        if stage2_checkpoint:
            self.logger.info(f"Loading Stage 2 model from {stage2_checkpoint}")
            self.stage2 = StenosisInference(stage2_checkpoint, self.config)
        else:
            self.logger.warning("No Stage 2 checkpoint provided")
            self.stage2 = None

        # Stage 3: SYNTAX Scoring
        self.logger.info("Initializing Stage 3 SYNTAX scorer")
        self.stage3 = SYNTAXScorer(
            self.config,
            use_learned_weights=(stage3_checkpoint is not None),
            learned_weights_checkpoint=stage3_checkpoint,
        )

        # Report generator
        self.report_generator = ClinicalReportGenerator(
            output_dir=str(self.config.visualization.output_dir / "reports")
        )

        self.logger.info("Pipeline initialization complete")

    def process_single_image(
        self,
        image_path: str,
        patient_id: Optional[str] = None,
        patient_info: Optional[Dict] = None,
        generate_report: bool = True,
        report_format: str = "pdf",
    ) -> Dict:
        """
        Process a single coronary angiography image through the entire pipeline.

        Args:
            image_path: Path to input image
            patient_id: Optional patient identifier
            patient_info: Optional patient clinical data
            generate_report: Whether to generate clinical report
            report_format: Report format ("pdf", "html", "json")

        Returns:
            Dictionary with all pipeline outputs
        """
        self.logger.info(f"Processing image: {image_path}")
        start_time = time.time()

        # Load image
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")

        patient_id = patient_id or Path(image_path).stem

        # Stage 1: Vessel Segmentation
        self.logger.info("Running Stage 1: Vessel Segmentation")
        stage1_start = time.time()

        if self.stage1 is not None:
            stage1_results = self.stage1.predict(image, confidence_threshold=0.5)
            self.logger.info(f"Detected {len(stage1_results['masks'])} vessel segments")
        else:
            self.logger.warning("Stage 1 not available, using mock results")
            stage1_results = self._mock_stage1_results(image.shape)

        stage1_time = time.time() - stage1_start

        # Stage 2: Stenosis Detection
        self.logger.info("Running Stage 2: Stenosis Detection")
        stage2_start = time.time()

        if self.stage2 is not None and len(stage1_results['masks']) > 0:
            stage2_results = self.stage2.process_stage1_output(
                image, stage1_results, threshold=0.5
            )
            num_stenotic = sum(stage2_results['is_stenotic'])
            self.logger.info(f"Detected {num_stenotic} stenotic lesions")
        else:
            self.logger.warning("Stage 2 not available or no vessels detected")
            stage2_results = self._mock_stage2_results(len(stage1_results['masks']))

        stage2_time = time.time() - stage2_start

        # Stage 3: SYNTAX Scoring
        self.logger.info("Running Stage 3: SYNTAX Scoring")
        stage3_start = time.time()

        syntax_results = self.stage3.compute_score(
            stage1_results, stage2_results, patient_info
        )
        self.logger.info(f"SYNTAX Score: {syntax_results['refined_score']:.1f}")
        self.logger.info(f"Risk Category: {syntax_results['risk_stratification']['risk_category']}")

        stage3_time = time.time() - stage3_start

        # Total time
        total_time = time.time() - start_time

        # Timing information
        timing = {
            'stage1_time': stage1_time,
            'stage2_time': stage2_time,
            'stage3_time': stage3_time,
            'total_time': total_time,
        }

        self.logger.info(f"Processing complete in {total_time:.2f}s")

        # Generate clinical report if requested
        report_path = None
        if generate_report:
            self.logger.info(f"Generating {report_format.upper()} report")
            report_path = self.report_generator.generate_report(
                patient_id, image, stage1_results, stage2_results,
                syntax_results, patient_info, output_format=report_format
            )
            self.logger.info(f"Report saved to: {report_path}")

        return {
            'patient_id': patient_id,
            'image_path': image_path,
            'stage1_results': stage1_results,
            'stage2_results': stage2_results,
            'syntax_results': syntax_results,
            'timing': timing,
            'report_path': report_path,
        }

    def process_batch(
        self,
        image_paths: List[str],
        patient_ids: Optional[List[str]] = None,
        patient_infos: Optional[List[Dict]] = None,
        generate_reports: bool = True,
        report_format: str = "pdf",
    ) -> List[Dict]:
        """
        Process a batch of images.

        Args:
            image_paths: List of image paths
            patient_ids: Optional list of patient IDs
            patient_infos: Optional list of patient clinical data
            generate_reports: Whether to generate reports
            report_format: Report format

        Returns:
            List of result dictionaries
        """
        self.logger.info(f"Processing batch of {len(image_paths)} images")

        if patient_ids is None:
            patient_ids = [None] * len(image_paths)

        if patient_infos is None:
            patient_infos = [None] * len(image_paths)

        results = []
        for i, (image_path, patient_id, patient_info) in enumerate(
            zip(image_paths, patient_ids, patient_infos)
        ):
            self.logger.info(f"Processing image {i+1}/{len(image_paths)}")
            try:
                result = self.process_single_image(
                    image_path, patient_id, patient_info,
                    generate_reports, report_format
                )
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing {image_path}: {e}")
                continue

        self.logger.info(f"Batch processing complete. {len(results)}/{len(image_paths)} successful")
        return results

    def visualize_results(
        self,
        results: List[Dict],
        output_dir: Optional[str] = None,
    ):
        """
        Generate dataset-wide visualizations.

        Args:
            results: List of pipeline results
            output_dir: Output directory for visualizations
        """
        if output_dir is None:
            output_dir = self.config.visualization.output_dir

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        plotter = ResultsPlotter(str(output_dir))

        # Extract data for plotting
        syntax_scores = [r['syntax_results']['refined_score'] for r in results]

        # Plot SYNTAX score distribution
        self.logger.info("Generating SYNTAX score distribution plot")
        plotter.plot_syntax_score_distribution(
            syntax_scores,
            output_path=str(output_dir / "syntax_distribution.png")
        )

        self.logger.info(f"Visualizations saved to {output_dir}")

    def save_results(
        self,
        results: List[Dict],
        output_path: str,
    ):
        """Save batch results to JSON"""
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = []
        for result in results:
            serializable = {
                'patient_id': result['patient_id'],
                'image_path': result['image_path'],
                'syntax_score': result['syntax_results']['refined_score'],
                'risk_category': result['syntax_results']['risk_stratification']['risk_category'],
                'num_lesions': result['syntax_results']['num_lesions'],
                'timing': result['timing'],
                'report_path': result['report_path'],
            }
            serializable_results.append(serializable)

        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        self.logger.info(f"Results saved to {output_path}")

    def _mock_stage1_results(self, image_shape: Tuple[int, int]) -> Dict:
        """Generate mock Stage 1 results for testing"""
        return {
            'masks': np.array([]),
            'labels': np.array([]),
            'scores': np.array([]),
            'boxes': np.array([]).reshape(0, 4),
        }

    def _mock_stage2_results(self, num_vessels: int) -> Dict:
        """Generate mock Stage 2 results for testing"""
        return {
            'vessel_classes': list(range(num_vessels)),
            'is_stenotic': [0] * num_vessels,
            'stenotic_probs': [0.0] * num_vessels,
            'severity_classes': [0] * num_vessels,
            'severity_names': ['healthy'] * num_vessels,
            'bboxes': [[0, 0, 0, 0]] * num_vessels,
        }


def main():
    """Main entry point for command-line usage"""
    parser = argparse.ArgumentParser(
        description="ARCADE Coronary Artery Analysis Pipeline"
    )

    parser.add_argument(
        '--image', type=str,
        help='Path to single input image'
    )
    parser.add_argument(
        '--image-dir', type=str,
        help='Directory containing multiple images'
    )
    parser.add_argument(
        '--patient-id', type=str,
        help='Patient ID (for single image)'
    )
    parser.add_argument(
        '--stage1-checkpoint', type=str,
        help='Path to Stage 1 model checkpoint'
    )
    parser.add_argument(
        '--stage2-checkpoint', type=str,
        help='Path to Stage 2 model checkpoint'
    )
    parser.add_argument(
        '--stage3-checkpoint', type=str,
        help='Path to Stage 3 learned weights checkpoint'
    )
    parser.add_argument(
        '--output-dir', type=str, default='outputs',
        help='Output directory for reports and visualizations'
    )
    parser.add_argument(
        '--report-format', type=str, default='pdf',
        choices=['pdf', 'html', 'json'],
        help='Report format'
    )
    parser.add_argument(
        '--no-report', action='store_true',
        help='Skip report generation'
    )
    parser.add_argument(
        '--config', type=str,
        help='Path to custom configuration YAML file'
    )

    args = parser.parse_args()

    # Load configuration
    if args.config:
        config = PipelineConfig.from_yaml(args.config)
    else:
        config = PipelineConfig()

    # Set output directory
    config.visualization.output_dir = Path(args.output_dir)

    # Initialize pipeline
    pipeline = ARCADEPipeline(
        config=config,
        stage1_checkpoint=args.stage1_checkpoint,
        stage2_checkpoint=args.stage2_checkpoint,
        stage3_checkpoint=args.stage3_checkpoint,
    )

    # Process images
    if args.image:
        # Single image mode
        result = pipeline.process_single_image(
            args.image,
            patient_id=args.patient_id,
            generate_report=not args.no_report,
            report_format=args.report_format,
        )

        print("\n" + "="*60)
        print("PROCESSING COMPLETE")
        print("="*60)
        print(f"Patient ID: {result['patient_id']}")
        print(f"SYNTAX Score: {result['syntax_results']['refined_score']:.1f}")
        print(f"Risk Category: {result['syntax_results']['risk_stratification']['risk_category']}")
        print(f"Processing Time: {result['timing']['total_time']:.2f}s")
        if result['report_path']:
            print(f"Report: {result['report_path']}")
        print("="*60)

    elif args.image_dir:
        # Batch mode
        image_dir = Path(args.image_dir)
        image_paths = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))

        results = pipeline.process_batch(
            [str(p) for p in image_paths],
            generate_reports=not args.no_report,
            report_format=args.report_format,
        )

        # Generate visualizations
        pipeline.visualize_results(results, args.output_dir)

        # Save summary
        pipeline.save_results(results, str(Path(args.output_dir) / "results_summary.json"))

        print("\n" + "="*60)
        print("BATCH PROCESSING COMPLETE")
        print("="*60)
        print(f"Processed: {len(results)}/{len(image_paths)} images")
        print(f"Mean SYNTAX Score: {np.mean([r['syntax_results']['refined_score'] for r in results]):.2f}")
        print(f"Results saved to: {args.output_dir}")
        print("="*60)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
