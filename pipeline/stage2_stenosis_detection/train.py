"""
Training Script for Stage 2: Stenosis Detection

Multi-task training for binary classification and severity grading.
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Dict, Optional
from pathlib import Path
import logging
import numpy as np

from .model import StenosisDetector, MultiTaskLoss
from .utils import create_dataloaders, compute_metrics
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import PipelineConfig


class StenosisTrainer:
    """
    Trainer for stenosis detection model.

    Features:
    - Multi-task learning (binary + severity)
    - Class-weighted loss for imbalanced data
    - Mixed precision training
    - Learning rate scheduling
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
    ):
        self.config = config or PipelineConfig()
        self.stage_config = self.config.stage2

        # Setup device
        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else "cpu"
        )

        # Setup logging
        logging.basicConfig(level=getattr(logging, self.config.log_level))
        self.logger = logging.getLogger(__name__)

        # Initialize model
        self.model = StenosisDetector(
            backbone=self.stage_config.backbone,
            pretrained=self.stage_config.pretrained,
            in_channels=self.config.data.num_channels,
            num_severity_classes=self.stage_config.num_severity_classes,
            hidden_dim=self.stage_config.hidden_dim,
            dropout_rate=self.stage_config.dropout_rate,
        )
        self.model.to(self.device)

        # Initialize loss function
        binary_weights = torch.tensor(
            self.stage_config.stenosis_class_weights, device=self.device
        ) if self.stage_config.use_class_weights else None

        severity_weights = torch.tensor(
            self.stage_config.severity_class_weights, device=self.device
        ) if self.stage_config.use_class_weights else None

        self.criterion = MultiTaskLoss(
            binary_weight=self.stage_config.binary_cls_weight,
            severity_weight=self.stage_config.severity_cls_weight,
            binary_class_weights=binary_weights,
            severity_class_weights=severity_weights,
        )

        # Initialize optimizer and scheduler
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.stage_config.learning_rate,
            weight_decay=self.stage_config.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=self.stage_config.num_epochs
        )

        # Mixed precision
        self.scaler = GradScaler()
        self.use_amp = self.device.type == "cuda"

        # TensorBoard
        if self.config.use_tensorboard:
            self.writer = SummaryWriter(
                log_dir=str(self.config.log_dir / "stage2_stenosis_detection")
            )
        else:
            self.writer = None

        # Training state
        self.best_f1 = 0.0
        self.epochs_without_improvement = 0
        self.global_step = 0

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        num_epochs: Optional[int] = None,
        early_stopping_patience: int = 10,
    ) -> Dict[str, list]:
        """Train the model"""
        num_epochs = num_epochs or self.stage_config.num_epochs
        history = {
            'train_loss': [],
            'val_binary_f1': [],
            'val_severity_f1': [],
        }

        self.logger.info(f"Starting training for {num_epochs} epochs")

        for epoch in range(num_epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader, epoch)
            history['train_loss'].append(train_loss)

            # Validation phase
            val_metrics = self._validate(val_loader)
            history['val_binary_f1'].append(val_metrics['binary_f1'])
            history['val_severity_f1'].append(val_metrics['severity_f1_macro'])

            # Update scheduler
            self.scheduler.step()

            # Logging
            self.logger.info(
                f"Epoch {epoch + 1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val Binary F1: {val_metrics['binary_f1']:.4f} - "
                f"Val Severity F1: {val_metrics['severity_f1_macro']:.4f}"
            )

            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                for name, value in val_metrics.items():
                    self.writer.add_scalar(f'Metrics/{name}', value, epoch)

            # Checkpointing
            combined_f1 = (val_metrics['binary_f1'] + val_metrics['severity_f1_macro']) / 2
            if combined_f1 > self.best_f1:
                self.best_f1 = combined_f1
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, is_best=True)
            else:
                self.epochs_without_improvement += 1

            # Early stopping
            if self.epochs_without_improvement >= early_stopping_patience:
                self.logger.info(f"Early stopping after {epoch + 1} epochs")
                break

        if self.writer:
            self.writer.close()

        return history

    def _train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        epoch: int,
    ) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]")

        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            targets = {k: v.to(self.device) for k, v in targets.items()}

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    predictions = self.model(images)
                    losses = self.criterion(predictions, targets)
                    loss = losses['total_loss']

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(images)
                losses = self.criterion(predictions, targets)
                loss = losses['total_loss']
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            self.global_step += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'binary': f'{losses["binary_loss"].item():.4f}',
                'severity': f'{losses["severity_loss"].item():.4f}',
            })

        return total_loss / len(train_loader)

    @torch.no_grad()
    def _validate(
        self,
        val_loader: torch.utils.data.DataLoader,
    ) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()

        all_predictions = {
            'is_stenotic': [],
            'stenotic_prob': [],
            'severity_class': [],
        }
        all_targets = {
            'binary_labels': [],
            'severity_labels': [],
        }

        for images, targets in tqdm(val_loader, desc="Validation"):
            images = images.to(self.device)

            predictions = self.model.predict(images)

            all_predictions['is_stenotic'].append(predictions['is_stenotic'].cpu().numpy())
            all_predictions['stenotic_prob'].append(predictions['stenotic_prob'].cpu().numpy())
            all_predictions['severity_class'].append(predictions['severity_class'].cpu().numpy())
            all_targets['binary_labels'].append(targets['binary_labels'].numpy())
            all_targets['severity_labels'].append(targets['severity_labels'].numpy())

        # Concatenate all batches
        all_predictions = {k: np.concatenate(v) for k, v in all_predictions.items()}
        all_targets = {k: np.concatenate(v) for k, v in all_targets.items()}

        return compute_metrics(all_predictions, all_targets)

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint_dir = self.config.checkpoint_dir / "stage2"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_f1': self.best_f1,
        }

        torch.save(checkpoint, checkpoint_dir / 'latest.pth')
        if is_best:
            torch.save(checkpoint, checkpoint_dir / 'best.pth')

    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_f1 = checkpoint.get('best_f1', 0.0)


def train_stage2(config: Optional[PipelineConfig] = None) -> Dict[str, list]:
    """Main training function for Stage 2"""
    config = config or PipelineConfig()

    # Note: In practice, you would create patch datasets from Stage 1 outputs
    # train_loader, val_loader = create_dataloaders(...)

    trainer = StenosisTrainer(config)
    # history = trainer.train(train_loader, val_loader)
    # return history

    return {}


if __name__ == "__main__":
    train_stage2()
