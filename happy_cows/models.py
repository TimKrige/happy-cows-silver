#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from transformers import AutoModel

# ======================================================================================
# ✅ Model Definitions
# ======================================================================================

class AuxiliaryModel(nn.Module):
    """S1 Model: Predicts Height, NDVI, or Crop_Type from a FULL image."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        if cfg.MODEL_FAMILY == 'dino':
            self.backbone = AutoModel.from_pretrained(cfg.MODEL_PATH)
            self.embed_dim = cfg.EMBED_DIM
        else:
            self.backbone = timm.create_model(
                cfg.MODEL_PATH, pretrained=True, num_classes=0
            )
            self.embed_dim = self.backbone.num_features

        # Freeze backbone initially
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze last 2 layers/stages for better feature learning
        if cfg.MODEL_FAMILY == 'dino':
            for layer in self.backbone.encoder.layer[-2:]:
                for param in layer.parameters():
                    param.requires_grad = True
        else:
            for stage in self.backbone.stages[-2:]:
                for param in stage.parameters():
                    param.requires_grad = True
            if hasattr(self.backbone, 'norm'):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = True

        # Prediction head
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1) # Output dim is 1 (Height, NDVI, or Crop_Type)
        )

    def forward(self, pixel_values):
        if self.cfg.MODEL_FAMILY == 'dino':
            x = self.backbone(pixel_values).last_hidden_state[:, 0, :]
        else:
            x = self.backbone.forward_features(pixel_values)
            x = x.mean(dim=[2, 3]) # Global Avg Pooling

        return self.head(x)

class BottomUpIntegralModel(nn.Module):
    """S3 Model: Predicts biomass per TILE using TILE features.

    NOTE: tabular_dim is determined by cfg.TABULAR_DIM:
        - 2 for (Pred_Height, Pred_NDVI)
        - 3 for (Pred_Height, Pred_NDVI, Pred_Crop_Type)
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tabular_dim = cfg.TABULAR_DIM  # IMPORTANT: Uses cfg to set dimension

        if cfg.MODEL_FAMILY == 'dino':
            self.backbone = AutoModel.from_pretrained(cfg.MODEL_PATH)
            self.embed_dim = cfg.EMBED_DIM
        else:
            self.backbone = timm.create_model(
                cfg.MODEL_PATH, pretrained=True, num_classes=0
            )
            self.embed_dim = self.backbone.num_features

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze last 2 layers/stages
        if cfg.MODEL_FAMILY == 'dino':
            for layer in self.backbone.encoder.layer[-2:]:
                for param in layer.parameters():
                    param.requires_grad = True
        else:
            for stage in self.backbone.stages[-2:]:
                for param in stage.parameters():
                    param.requires_grad = True
            if hasattr(self.backbone, 'norm'):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = True

        # Feature processor
        self.feature_processor = nn.Sequential(
            nn.LayerNorm(self.embed_dim + self.tabular_dim),
            nn.Linear(self.embed_dim + self.tabular_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # Tile biomass head
        self.tile_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 3) # Green, Dead, Clover
        )

        # Auxiliary dead detection head
        self.dead_detection_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1) # Logit for "has_dead"
        )

    def forward(self, pixel_values, tabular_features):
        if self.cfg.MODEL_FAMILY == 'dino':
            x = self.backbone(pixel_values).last_hidden_state[:, 0, :]
        else:
            x = self.backbone.forward_features(pixel_values)
            x = x.mean(dim=[2, 3])

        combined = torch.cat([x, tabular_features], dim=1)
        shared_features = self.feature_processor(combined)

        tile_logits = self.tile_head(shared_features)
        dead_logits = self.dead_detection_head(shared_features)

        # Use ReLU to ensure predictions are non-negative
        tile_preds = F.relu(tile_logits)

        return tile_preds, dead_logits
