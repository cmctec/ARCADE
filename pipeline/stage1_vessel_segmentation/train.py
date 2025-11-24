"""
Training Script for Stage 1: Vessel Segmentation

Supports training Mask R-CNN or YOLACT models with:
- Mixed precision training
- Learning rate scheduling
- Checkpoint saving
- TensorBoard logging
"""

import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Dict, Optional, Tuple
from pathlib import Path
import json
import logging

from .model import MaskRCNN, YOLACT
from .utils import create_dataloaders, compute_map
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import PipelineConfig, Stage1Config


class VesselSegmentationTrainer:
    """
    Trainer for vessel segmentation models (Mask R-CNN or YOLACT).

    Features:
    - Mixed precision training
    - Gradient accumulation
    - Early stopping
    - Best model checkpointing
    - TensorBoard logging
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        model_type: str = "mask_rcnn",
    ):
        self.config = config or PipelineConfig()
        self.stage_config = self.config.stage1
        self.model_type = model_type

        # Setup device
        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else "cpu"
        )

        # Setup logging
        logging.basicConfig(level=getattr(logging, self.config.log_level))
        self.logger = logging.getLogger(__name__)

        # Initialize model
        self.model = self._build_model()
        self.model.to(self.device)

        # Initialize optimizer and scheduler
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.stage_config.learning_rate,
            weight_decay=self.stage_config.weight_decay,
        )
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2
        )

        # Mixed precision training
        self.scaler = GradScaler()
        self.use_amp = self.device.type == "cuda"

        # TensorBoard
        if self.config.use_tensorboard:
            self.writer = SummaryWriter(
                log_dir=str(self.config.log_dir / "stage1_vessel_segmentation")
            )
        else:
            self.writer = None

        # Training state
        self.best_map = 0.0
        self.epochs_without_improvement = 0
        self.global_step = 0

    def _build_model(self) -> nn.Module:
        """Build the segmentation model based on configuration"""
        if self.model_type == "mask_rcnn":
            return MaskRCNN(
                num_classes=self.stage_config.num_classes,
                backbone_name=self.stage_config.backbone,
                pretrained=self.stage_config.pretrained,
                fpn_channels=self.stage_config.fpn_channels,
                in_channels=self.config.data.num_channels,
            )
        elif self.model_type == "yolact":
            return YOLACT(
                num_classes=self.stage_config.num_classes,
                backbone_name=self.stage_config.backbone,
                pretrained=self.stage_config.pretrained,
                fpn_channels=self.stage_config.fpn_channels,
                in_channels=self.config.data.num_channels,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        num_epochs: Optional[int] = None,
        early_stopping_patience: int = 15,
    ) -> Dict[str, float]:
        """
        Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs (default from config)
            early_stopping_patience: Epochs without improvement before stopping

        Returns:
            Dictionary with training history
        """
        num_epochs = num_epochs or self.stage_config.num_epochs
        history = {
            'train_loss': [],
            'val_map': [],
        }

        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Model: {self.model_type}")
        self.logger.info(f"Device: {self.device}")

        for epoch in range(num_epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader, epoch)
            history['train_loss'].append(train_loss)

            # Validation phase
            val_metrics = self._validate(val_loader)
            val_map = val_metrics.get('mAP', 0.0)
            history['val_map'].append(val_map)

            # Update scheduler
            self.scheduler.step()

            # Logging
            self.logger.info(
                f"Epoch {epoch + 1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val mAP: {val_map:.4f}"
            )

            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('mAP/val', val_map, epoch)
                self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)

            # Checkpointing
            if val_map > self.best_map:
                self.best_map = val_map
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, is_best=True)
                self.logger.info(f"New best model saved (mAP: {val_map:.4f})")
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
        num_batches = len(train_loader)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]")

        for batch_idx, (images, targets) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            # Forward pass with mixed precision
            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    losses = self.model(images, targets)
                    loss = sum(losses.values())

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses = self.model(images, targets)
                loss = sum(losses.values())
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            self.global_step += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}',
            })

            # Log individual losses
            if self.writer and batch_idx % 10 == 0:
                for name, value in losses.items():
                    self.writer.add_scalar(f'Loss/{name}', value.item(), self.global_step)

        return total_loss / num_batches

    @torch.no_grad()
    def _validate(
        self,
        val_loader: torch.utils.data.DataLoader,
    ) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        all_predictions = []
        all_targets = []

        pbar = tqdm(val_loader, desc="Validation")

        for images, targets in pbar:
            images = images.to(self.device)

            # Get predictions
            predictions = self.model(images)

            # Move to CPU for evaluation
            for pred in predictions:
                all_predictions.append({
                    k: v.cpu() for k, v in pred.items()
                })
            all_targets.extend(targets)

        # Compute metrics
        metrics = compute_map(all_predictions, all_targets)
        return metrics

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint_dir = self.config.checkpoint_dir / "stage1"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_map': self.best_map,
            'config': {
                'model_type': self.model_type,
                'num_classes': self.stage_config.num_classes,
                'backbone': self.stage_config.backbone,
            },
        }

        # Save latest checkpoint
        torch.save(checkpoint, checkpoint_dir / 'latest.pth')

        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, checkpoint_dir / 'best.pth')

    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_map = checkpoint.get('best_map', 0.0)
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")


def train_stage1(
    config: Optional[PipelineConfig] = None,
    model_type: str = "mask_rcnn",
) -> Dict[str, float]:
    """
    Main training function for Stage 1.

    Args:
        config: Pipeline configuration
        model_type: "mask_rcnn" or "yolact"

    Returns:
        Training history
    """
    config = config or PipelineConfig()

    # Create data loaders
    train_loader, val_loader = create_dataloaders(
        train_images_dir=str(config.data.train_images_dir),
        train_annotations=str(config.data.train_annotations),
        val_images_dir=str(config.data.val_images_dir),
        val_annotations=str(config.data.val_annotations),
        batch_size=config.stage1.batch_size,
        num_workers=config.num_workers,
        image_size=config.data.image_size,
    )

    # Create trainer and train
    trainer = VesselSegmentationTrainer(config, model_type)
    history = trainer.train(train_loader, val_loader)

    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Stage 1: Vessel Segmentation")
    parser.add_argument("--model", type=str, default="mask_rcnn", choices=["mask_rcnn", "yolact"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    config = PipelineConfig()
    config.stage1.batch_size = args.batch_size
    if args.lr:
        config.stage1.learning_rate = args.lr
    if args.epochs:
        config.stage1.num_epochs = args.epochs

    history = train_stage1(config, args.model)
    print(f"Training complete. Best mAP: {max(history['val_map']):.4f}")
