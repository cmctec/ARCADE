"""
SYNTAX Score Rules Implementation

Implements the SYNTAX scoring algorithm based on:
- Vessel segment weights (myocardial territory)
- Lesion characteristics (stenosis severity, length, location)
- Bifurcation/trifurcation involvement
- Total occlusions and calcifications
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config import SYNTAX_SEGMENT_WEIGHTS, VESSEL_CLASSES


@dataclass
class LesionCharacteristics:
    """Characteristics of a coronary lesion for SYNTAX scoring"""
    vessel_segment: str
    severity: int  # 0-4 (healthy, mild, moderate, severe, occluded)
    length: float  # in mm
    is_total_occlusion: bool
    is_bifurcation: bool
    is_trifurcation: bool
    is_ostial: bool
    is_aorto_ostial: bool
    is_calcified: bool
    is_thrombus: bool


class SYNTAXRules:
    """
    Rule-based SYNTAX scoring algorithm.

    Implements the standard SYNTAX score calculation based on
    clinical guidelines and anatomical considerations.
    """

    def __init__(self):
        """Initialize with standard SYNTAX weights"""
        self.segment_weights = SYNTAX_SEGMENT_WEIGHTS.copy()

        # Stenosis severity multipliers
        self.severity_multipliers = {
            0: 0.0,   # Healthy
            1: 0.0,   # Mild (<50%) - not scored in SYNTAX
            2: 1.0,   # Moderate (50-69%)
            3: 2.0,   # Severe (70-99%)
            4: 5.0,   # Total occlusion (100%)
        }

        # Lesion characteristic adjustments
        self.total_occlusion_points = 5
        self.bifurcation_multiplier = 1.5
        self.trifurcation_multiplier = 2.0
        self.ostial_multiplier = 1.5
        self.aorto_ostial_points = 1
        self.long_lesion_threshold = 20  # mm
        self.long_lesion_multiplier = 1.5

    def compute_lesion_score(self, lesion: LesionCharacteristics) -> float:
        """
        Compute SYNTAX score for a single lesion.

        Args:
            lesion: Lesion characteristics

        Returns:
            SYNTAX score contribution from this lesion
        """
        # Get base segment weight
        segment_weight = self.segment_weights.get(lesion.vessel_segment, 1.0)

        # Skip if severity is below threshold (< 50% stenosis)
        if lesion.severity < 2:
            return 0.0

        # Base score from severity
        severity_mult = self.severity_multipliers[lesion.severity]
        score = segment_weight * severity_mult

        # Total occlusion adds significant points
        if lesion.is_total_occlusion or lesion.severity == 4:
            score += self.total_occlusion_points

        # Bifurcation/trifurcation involvement
        if lesion.is_trifurcation:
            score *= self.trifurcation_multiplier
        elif lesion.is_bifurcation:
            score *= self.bifurcation_multiplier

        # Ostial lesions
        if lesion.is_aorto_ostial:
            score += self.aorto_ostial_points
        elif lesion.is_ostial:
            score *= self.ostial_multiplier

        # Long lesions (>20mm)
        if lesion.length > self.long_lesion_threshold:
            score *= self.long_lesion_multiplier

        # Calcification (adds complexity)
        if lesion.is_calcified:
            score *= 1.2

        # Thrombus present
        if lesion.is_thrombus:
            score *= 1.2

        return score

    def compute_total_score(self, lesions: List[LesionCharacteristics]) -> Dict[str, float]:
        """
        Compute total SYNTAX score from multiple lesions.

        Args:
            lesions: List of lesion characteristics

        Returns:
            Dictionary with total score and component breakdown
        """
        total_score = 0.0
        lesion_scores = []
        vessel_scores = {}

        for lesion in lesions:
            lesion_score = self.compute_lesion_score(lesion)
            total_score += lesion_score
            lesion_scores.append(lesion_score)

            # Track per-vessel scores
            vessel = lesion.vessel_segment
            vessel_scores[vessel] = vessel_scores.get(vessel, 0.0) + lesion_score

        return {
            'total_score': total_score,
            'lesion_scores': lesion_scores,
            'vessel_scores': vessel_scores,
            'num_lesions': len(lesions),
            'num_total_occlusions': sum(1 for l in lesions if l.is_total_occlusion),
            'num_bifurcations': sum(1 for l in lesions if l.is_bifurcation),
            'num_trifurcations': sum(1 for l in lesions if l.is_trifurcation),
        }

    def stratify_risk(self, total_score: float) -> Dict[str, any]:
        """
        Stratify patient risk based on SYNTAX score.

        Risk categories:
        - Low risk: ≤22
        - Intermediate risk: 23-32
        - High risk: ≥33

        Args:
            total_score: SYNTAX score

        Returns:
            Risk stratification dictionary
        """
        if total_score <= 22:
            risk_category = "Low Risk"
            recommendation = "PCI or CABG acceptable"
            mortality_risk = "Low"
        elif total_score <= 32:
            risk_category = "Intermediate Risk"
            recommendation = "Consider CABG over PCI; Heart Team decision"
            mortality_risk = "Moderate"
        else:
            risk_category = "High Risk"
            recommendation = "CABG preferred; PCI high risk"
            mortality_risk = "High"

        return {
            'score': total_score,
            'risk_category': risk_category,
            'recommendation': recommendation,
            'mortality_risk': mortality_risk,
        }

    def from_pipeline_outputs(
        self,
        stage1_outputs: Dict,
        stage2_outputs: Dict,
    ) -> List[LesionCharacteristics]:
        """
        Convert pipeline outputs to lesion characteristics.

        Args:
            stage1_outputs: Vessel segmentation results
            stage2_outputs: Stenosis detection results

        Returns:
            List of lesion characteristics
        """
        lesions = []

        vessel_labels = stage1_outputs.get('labels', [])
        vessel_masks = stage1_outputs.get('masks', [])

        stenotic_flags = stage2_outputs.get('is_stenotic', [])
        severities = stage2_outputs.get('severity_classes', [])

        for i, (vessel_id, is_stenotic, severity) in enumerate(
            zip(vessel_labels, stenotic_flags, severities)
        ):
            # Only process stenotic lesions
            if not is_stenotic or severity < 2:
                continue

            # Map vessel ID to segment name
            vessel_name = VESSEL_CLASSES.get(int(vessel_id), f"segment_{vessel_id}")

            # Estimate lesion length from mask (simplified)
            if i < len(vessel_masks):
                mask = vessel_masks[i]
                ys, xs = np.where(mask > 0.5)
                if len(xs) > 0:
                    # Rough length estimate (pixels to mm, assuming ~0.2mm/pixel)
                    length = np.sqrt((xs.max() - xs.min())**2 + (ys.max() - ys.min())**2) * 0.2
                else:
                    length = 10.0
            else:
                length = 10.0

            # Determine lesion characteristics (would need more sophisticated detection)
            lesion = LesionCharacteristics(
                vessel_segment=vessel_name,
                severity=int(severity),
                length=length,
                is_total_occlusion=(severity == 4),
                is_bifurcation=self._is_bifurcation_segment(vessel_name),
                is_trifurcation=self._is_trifurcation_segment(vessel_name),
                is_ostial=self._is_ostial_segment(vessel_name),
                is_aorto_ostial=(vessel_name == "LM"),
                is_calcified=False,  # Would need additional detection
                is_thrombus=False,   # Would need additional detection
            )

            lesions.append(lesion)

        return lesions

    def _is_bifurcation_segment(self, vessel_name: str) -> bool:
        """Check if segment is at a bifurcation"""
        bifurcation_segments = [
            "LM", "LAD_proximal", "LCx_proximal",
            "RCA_proximal", "RCA_mid"
        ]
        return vessel_name in bifurcation_segments

    def _is_trifurcation_segment(self, vessel_name: str) -> bool:
        """Check if segment is at a trifurcation"""
        # Left main is the primary trifurcation
        return vessel_name == "LM"

    def _is_ostial_segment(self, vessel_name: str) -> bool:
        """Check if segment is ostial"""
        ostial_segments = ["LM", "RCA_proximal", "LAD_proximal", "LCx_proximal"]
        return vessel_name in ostial_segments


class EnhancedSYNTAXRules(SYNTAXRules):
    """
    Enhanced SYNTAX rules with additional clinical factors.

    Incorporates:
    - Syntax II score elements (age, creatinine, LVEF)
    - Anatomical complexity modifiers
    - Collateral circulation
    """

    def __init__(
        self,
        patient_age: Optional[int] = None,
        lvef: Optional[float] = None,  # Left ventricular ejection fraction (%)
        creatinine: Optional[float] = None,  # mg/dL
    ):
        super().__init__()
        self.patient_age = patient_age
        self.lvef = lvef
        self.creatinine = creatinine

    def compute_syntax_ii_score(self, anatomical_score: float) -> Dict[str, float]:
        """
        Compute SYNTAX II score incorporating clinical factors.

        SYNTAX II = Anatomical SYNTAX + Clinical factors
        """
        if any(x is None for x in [self.patient_age, self.lvef, self.creatinine]):
            return {
                'syntax_ii_score': anatomical_score,
                'clinical_adjustment': 0.0,
                'note': 'Clinical factors not provided, using anatomical score only'
            }

        # Age adjustment (points increase with age)
        age_points = 0
        if self.patient_age >= 60:
            age_points += (self.patient_age - 60) * 0.5

        # LVEF adjustment (lower LVEF = higher risk)
        lvef_points = 0
        if self.lvef < 50:
            lvef_points += (50 - self.lvef) * 0.3
        if self.lvef < 30:
            lvef_points += 5  # Critical LVEF

        # Creatinine adjustment (renal function)
        creatinine_points = 0
        if self.creatinine > 1.5:
            creatinine_points += (self.creatinine - 1.5) * 2

        clinical_adjustment = age_points + lvef_points + creatinine_points
        syntax_ii = anatomical_score + clinical_adjustment

        return {
            'syntax_ii_score': syntax_ii,
            'anatomical_score': anatomical_score,
            'clinical_adjustment': clinical_adjustment,
            'age_points': age_points,
            'lvef_points': lvef_points,
            'creatinine_points': creatinine_points,
        }
