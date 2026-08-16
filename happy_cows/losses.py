#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn

# ======================================================================================
# ✅ Loss Function
# ======================================================================================

class IntegralLoss(nn.Module):
    """S3 Loss: Calculates loss on the SUM of tiles.

    Matches notebook's bottom-up loss (component weights kept for compatibility
    but not used since tile-level loss is disabled).
    """
    def __init__(self, lambda_total=1.0, lambda_dead=0.1,
                 component_weights=None):
        super().__init__()
        self.lambda_total = lambda_total
        self.lambda_dead = lambda_dead
        # Component weights (from notebook, but tile-level loss is disabled)
        self.component_weights = component_weights or {
            'green': 1.0, 'dead': 3.0, 'clover': 1.5
        }
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, tile_preds, dead_logits, image_totals, dead_labels, image_ids):
        # tile_preds shape: (B, 3)
        # image_ids shape: (B,)

        total_losses = []

        for img_id in torch.unique(image_ids):
            mask = (image_ids == img_id)

            # Sum predictions for all tiles of this image
            pred_total = tile_preds[mask].sum(dim=0) # (3,)
            true_total = image_totals[mask][0]       # (3,)

            # Compute loss in log-space (matches competition metric)
            loss_img = self.mse_loss(
                torch.log1p(pred_total),
                torch.log1p(true_total)
            )
            total_losses.append(loss_img)

        # Average loss across all images in the batch
        total_loss = torch.stack(total_losses).mean() * self.lambda_total

        # Auxiliary dead detection loss
        dead_loss = self.bce_loss(dead_logits, dead_labels) * self.lambda_dead

        combined_loss = total_loss + dead_loss

        return combined_loss, total_loss, dead_loss
