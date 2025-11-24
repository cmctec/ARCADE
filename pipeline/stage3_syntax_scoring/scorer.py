"""
SYNTAX Scorer - Combines Rule-based and Learned Components

Main interface for computing SYNTAX scores from pipeline outputs.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from .rules import SYNTAXRules, LesionCharacteristics, EnhancedSYNTAXRules
from .learned_weights import LearnedWeightNetwork, FeatureExtractor
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import PipelineConfig


class SYNTAXScorer:
    """
    Main SYNTAX scoring interface.

    Combines:
    - Rule-based SYNTAX scoring (standard clinical algorithm)
    - Learned weight refinements (from neural network)
    - Risk stratification
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        use_learned_weights: bool = True,
        learned_weights_checkpoint: Optional[str] = None,
    ):
        self.config = config or PipelineConfig()
        self.use_learned_weights = use_learned_weights

        # Initialize rule-based scorer
        self.rules = SYNTAXRules()

        # Initialize learned weight network
        if use_learned_weights:
            self.feature_extractor = FeatureExtractor(output_dim=64)
            self.weight_network = LearnedWeightNetwork(
                input_dim=64,
                hidden_dims=self.config.stage3.hidden_dims,
                dropout_rate=self.config.stage3.dropout_rate,
            )

            # Load checkpoint if provided
            if learned_weights_checkpoint is not None:
                self._load_checkpoint(learned_weights_checkpoint)

            self.weight_network.eval()
        else:
            self.feature_extractor = None
            self.weight_network = None

        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else "cpu"
        )

        if self.weight_network is not None:
            self.weight_network.to(self.device)

    def compute_score(
        self,
        stage1_outputs: Dict,
        stage2_outputs: Dict,
        patient_info: Optional[Dict] = None,
    ) -> Dict[str, any]:
        """
        Compute SYNTAX score from pipeline outputs.

        Args:
            stage1_outputs: Vessel segmentation results
            stage2_outputs: Stenosis detection results
            patient_info: Optional patient clinical data

        Returns:
            Dictionary with:
            - 'anatomical_score': Rule-based SYNTAX score
            - 'refined_score': Score with learned weights (if enabled)
            - 'risk_stratification': Risk category and recommendations
            - 'component_scores': Breakdown by vessel/lesion
            - 'lesion_details': Individual lesion contributions
        """
        # Convert pipeline outputs to lesion characteristics
        lesions = self.rules.from_pipeline_outputs(stage1_outputs, stage2_outputs)

        # Compute rule-based score
        anatomical_results = self.rules.compute_total_score(lesions)
        anatomical_score = anatomical_results['total_score']

        # Apply learned weight refinements if enabled
        if self.use_learned_weights and self.weight_network is not None:
            refined_score = self._apply_learned_weights(
                stage1_outputs, stage2_outputs, lesions, anatomical_score
            )
        else:
            refined_score = anatomical_score

        # Risk stratification
        risk_info = self.rules.stratify_risk(refined_score)

        # Enhanced scoring with clinical factors if available
        if patient_info is not None:
            enhanced_scorer = EnhancedSYNTAXRules(
                patient_age=patient_info.get('age'),
                lvef=patient_info.get('lvef'),
                creatinine=patient_info.get('creatinine'),
            )
            syntax_ii_results = enhanced_scorer.compute_syntax_ii_score(refined_score)
        else:
            syntax_ii_results = None

        return {
            'anatomical_score': anatomical_score,
            'refined_score': refined_score,
            'syntax_ii_results': syntax_ii_results,
            'risk_stratification': risk_info,
            'component_scores': anatomical_results,
            'lesion_details': self._format_lesion_details(lesions, anatomical_results),
            'num_lesions': len(lesions),
        }

    @torch.no_grad()
    def _apply_learned_weights(
        self,
        stage1_outputs: Dict,
        stage2_outputs: Dict,
        lesions: List[LesionCharacteristics],
        base_score: float,
    ) -> float:
        """Apply learned weight refinements to base score"""
        if not lesions:
            return base_score

        # Extract features
        vessel_features, lesion_features = self.feature_extractor(
            stage1_outputs, stage2_outputs, lesions
        )

        if vessel_features.size(0) == 0 or lesion_features.size(0) == 0:
            return base_score

        # Pad features to same length
        max_len = max(vessel_features.size(0), lesion_features.size(0))
        if vessel_features.size(0) < max_len:
            padding = torch.zeros(max_len - vessel_features.size(0), 64)
            vessel_features = torch.cat([vessel_features, padding], dim=0)
        if lesion_features.size(0) < max_len:
            padding = torch.zeros(max_len - lesion_features.size(0), 64)
            lesion_features = torch.cat([lesion_features, padding], dim=0)

        # Add batch dimension
        vessel_features = vessel_features.unsqueeze(0).to(self.device)
        lesion_features = lesion_features.unsqueeze(0).to(self.device)

        # Get refined weights
        outputs = self.weight_network(vessel_features, lesion_features)

        # Apply refinement (weighted combination)
        risk_adjustment = outputs['risk_score'].item()

        # Combine base score with learned adjustment
        refined_score = base_score * (1 + risk_adjustment * 0.1)  # 10% max adjustment

        return max(0.0, refined_score)  # Ensure non-negative

    def _format_lesion_details(
        self,
        lesions: List[LesionCharacteristics],
        results: Dict,
    ) -> List[Dict]:
        """Format lesion details for reporting"""
        lesion_details = []

        for i, (lesion, score) in enumerate(zip(lesions, results['lesion_scores'])):
            details = {
                'index': i,
                'vessel_segment': lesion.vessel_segment,
                'severity': lesion.severity,
                'severity_name': ['Healthy', 'Mild', 'Moderate', 'Severe', 'Occluded'][lesion.severity],
                'length_mm': lesion.length,
                'score_contribution': score,
                'characteristics': {
                    'total_occlusion': lesion.is_total_occlusion,
                    'bifurcation': lesion.is_bifurcation,
                    'trifurcation': lesion.is_trifurcation,
                    'ostial': lesion.is_ostial,
                    'aorto_ostial': lesion.is_aorto_ostial,
                    'calcified': lesion.is_calcified,
                    'thrombus': lesion.is_thrombus,
                }
            }
            lesion_details.append(details)

        return lesion_details

    def _load_checkpoint(self, checkpoint_path: str):
        """Load learned weight network checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.weight_network.load_state_dict(checkpoint['model_state_dict'])

    def batch_score(
        self,
        pipeline_outputs: List[Tuple[Dict, Dict]],
        patient_infos: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """
        Compute SYNTAX scores for multiple patients.

        Args:
            pipeline_outputs: List of (stage1_outputs, stage2_outputs) tuples
            patient_infos: Optional list of patient clinical data

        Returns:
            List of scoring results
        """
        results = []

        if patient_infos is None:
            patient_infos = [None] * len(pipeline_outputs)

        for (stage1, stage2), patient_info in zip(pipeline_outputs, patient_infos):
            result = self.compute_score(stage1, stage2, patient_info)
            results.append(result)

        return results


class SYNTAXScorerTrainer:
    """
    Trainer for the learned weight component of SYNTAX scorer.

    Requires dataset of:
    - Pipeline outputs (Stage 1 & 2)
    - Ground truth SYNTAX scores (from expert annotations)
    - Clinical outcomes (optional, for outcome prediction)
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
    ):
        self.config = config or PipelineConfig()
        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else "cpu"
        )

        # Initialize networks
        self.feature_extractor = FeatureExtractor(output_dim=64)
        self.weight_network = LearnedWeightNetwork(
            input_dim=64,
            hidden_dims=self.config.stage3.hidden_dims,
            dropout_rate=self.config.stage3.dropout_rate,
        )

        self.weight_network.to(self.device)

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.weight_network.parameters(),
            lr=self.config.stage3.learning_rate,
        )

        # Loss function (MSE for score regression)
        self.criterion = torch.nn.MSELoss()

    def train_epoch(
        self,
        dataloader: torch.utils.data.DataLoader,
    ) -> float:
        """Train for one epoch"""
        self.weight_network.train()
        total_loss = 0.0

        for batch in dataloader:
            stage1_outputs, stage2_outputs, target_scores = batch

            # Extract features
            vessel_features, lesion_features = self.feature_extractor(
                stage1_outputs, stage2_outputs, []
            )

            # Forward pass
            outputs = self.weight_network(vessel_features, lesion_features)
            predicted_scores = outputs['risk_score']

            # Compute loss
            loss = self.criterion(predicted_scores, target_scores)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def save_checkpoint(self, path: str, epoch: int):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.weight_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        torch.save(checkpoint, path)


def compute_syntax_score(
    stage1_outputs: Dict,
    stage2_outputs: Dict,
    config: Optional[PipelineConfig] = None,
    use_learned_weights: bool = True,
) -> Dict:
    """
    Convenience function for computing SYNTAX score.

    Args:
        stage1_outputs: Vessel segmentation results
        stage2_outputs: Stenosis detection results
        config: Pipeline configuration
        use_learned_weights: Whether to use learned weight refinements

    Returns:
        SYNTAX scoring results
    """
    scorer = SYNTAXScorer(
        config=config,
        use_learned_weights=use_learned_weights,
    )

    return scorer.compute_score(stage1_outputs, stage2_outputs)
