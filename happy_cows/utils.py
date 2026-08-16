#!/usr/bin/env python
# coding: utf-8

import numpy as np
import torch
from torchvision import transforms
from transformers import AutoImageProcessor

# ======================================================================================
# ✅ Helper Functions (Seed, Transforms)
# ======================================================================================

def seed_everything(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_transforms(cfg, tile: bool = False):
    """Get the correct image transforms based on model family."""
    size = cfg.TILE_SIZE if tile else cfg.IMG_SIZE

    if cfg.MODEL_FAMILY == 'dino':
        processor = AutoImageProcessor.from_pretrained(cfg.MODEL_PATH)
        # Let the processor handle resizing with its patch-aware logic
        # Do NOT manually resize - the processor knows best!
        return lambda img: processor(
            img, size={'height': size, 'width': size}, return_tensors='pt'
        )['pixel_values'][0]
    else:
        # ConvNext uses standard torchvision transforms
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
