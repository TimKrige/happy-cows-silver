#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import json
from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

from .utils import get_transforms
from .models import AuxiliaryModel, BottomUpIntegralModel
from .datasets import (
    FullImageAuxDataset, TiledImageAuxDataset,
    TiledBiomassDataset, ImageGroupedBatchSampler
)
from .losses import IntegralLoss
import torch.nn.functional as F

# ======================================================================================
# ✅ Core Training Functions
# ======================================================================================

def load_data(cfg, use_state_folds: bool = False) -> pd.DataFrame:
    """Loads and prepares the main df_images.

    For S1: Uses representative tiles from S1_TILES_DIR (500px tiles)
    For S2/S3: Uses full images from train directory (to extract 8 tiles)

    If cfg.USE_CROP_TYPE is True, adds Crop_Type column.
    If use_state_folds is True, creates folds based on State instead of stratified height.
    """
    print(f"Loading data from {cfg.BASE_PATH / 'train.csv'}")
    df_long = pd.read_csv(cfg.BASE_PATH / 'train.csv')

    # Pivot to wide format
    metadata_cols = ['image_path', 'Species', 'State', 'Height_Ave_cm', 'Pre_GSHH_NDVI']
    metadata_df = df_long[metadata_cols].drop_duplicates().reset_index(drop=True)
    df_images = df_long.pivot_table(
        index='image_path', columns='target_name', values='target'
    ).reset_index()
    df_images = df_images.merge(metadata_df, on='image_path', how='left')

    # Extract image_id from image_path for matching with representative tiles
    df_images['image_id'] = df_images['image_path'].apply(lambda x: Path(x).stem)
    # Add numeric image index for loss computation
    df_images['image_idx'] = range(len(df_images))

    # Add two path columns:
    # - s1_image_path: representative tile for S1 (500px, from labeling tool)
    # - image_path: full image for S2/S3 (2000x1000, for extracting 8 tiles)
    df_images['s1_image_path'] = df_images['image_id'].apply(
        lambda x: cfg.S1_TILES_DIR / f'{x}.jpg'
    )
    df_images['image_path'] = df_images['image_path'].apply(
        lambda x: cfg.BASE_PATH / x
    )

    # Filter to only images that have representative tiles for S1
    initial_count = len(df_images)
    df_images['s1_tile_exists'] = df_images['s1_image_path'].apply(lambda x: x.exists())
    df_images = df_images[df_images['s1_tile_exists']].drop(columns=['s1_tile_exists']).reset_index(drop=True)
    if len(df_images) < initial_count:
        print(f"⚠️  Filtered out {initial_count - len(df_images)} images without representative S1 tiles")
        print(f"   Remaining: {len(df_images)} images with tiles in {cfg.S1_TILES_DIR}")

    # Store image-level totals for S3 loss
    df_images['Image_Total_Green'] = df_images['Dry_Green_g']
    df_images['Image_Total_Dead'] = df_images['Dry_Dead_g']
    df_images['Image_Total_Clover'] = df_images['Dry_Clover_g']

    # Add Crop_Type if using crop-aware model
    if cfg.USE_CROP_TYPE:
        df_images['Crop_Type'] = df_images['Species'].apply(
            lambda x: 1.0 if 'Lucerne' in x else 0.0
        ).astype(np.float32)
        print(f"Crop_Type distribution: {df_images['Crop_Type'].value_counts().to_dict()}")

    # Apply log1p to skewed height
    df_images['Height_Ave_cm_log'] = np.log1p(df_images['Height_Ave_cm'])

    # Create folds
    if use_state_folds:
        # State-based folds (each state is one fold)
        # States: Tas, NSW, Vic, WA (4 states = 4 folds)
        state_to_fold = {'Tas': 0, 'NSW': 1, 'Vic': 2, 'WA': 3}
        df_images['fold'] = df_images['State'].map(state_to_fold)
        print(f"Loaded and prepared {len(df_images)} images.")
        print(f"Folds (State-based): {df_images.groupby('fold')['State'].first().to_dict()}")
        print(f"Fold sizes: {df_images['fold'].value_counts().sort_index().to_dict()}")
    else:
        # Create bins for stratification
        df_images['height_bin'] = pd.qcut(
            df_images['Height_Ave_cm_log'], q=5, labels=False, duplicates='drop'
        )

        # Create folds with StratifiedKFold
        skf = StratifiedKFold(n_splits=cfg.N_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
        df_images['fold'] = -1
        for fold, (_, val_idx) in enumerate(skf.split(df_images, df_images['height_bin'])):
            df_images.loc[val_idx, 'fold'] = fold

        print(f"Loaded and prepared {len(df_images)} images.")
        print(f"Folds (StratifiedKFold on log-height): {df_images['fold'].value_counts().sort_index().to_dict()}")

    return df_images

def run_stage1(cfg, df_images: pd.DataFrame) -> dict:
    """Trains Stage 1 (Auxiliary) models, fitting scalers within each fold.

    Trains Height, NDVI, and optionally Crop_Type (if cfg.USE_CROP_TYPE).
    """
    print("\n" + "="*60)
    print("🚀 STARTING STAGE 1: Auxiliary Model Training")
    print(f"   Model: {cfg.MODEL_FAMILY} {cfg.MODEL_SIZE}, Device: {cfg.DEVICE}")
    if cfg.USE_CROP_TYPE:
        print(f"   Using Crop_Type feature (tabular_dim={cfg.TABULAR_DIM})")
    print("="*60)

    scalers = {}
    transform = get_transforms(cfg, tile=False)

    # Define tasks based on USE_CROP_TYPE
    if cfg.USE_CROP_TYPE:
        tasks = [
            ('Height', 'Height_scaled'),
            ('NDVI', 'NDVI_scaled'),
            ('Crop_Type', 'Crop_Type')
        ]
    else:
        tasks = [
            ('Height', 'Height_scaled'),
            ('NDVI', 'NDVI_scaled')
        ]

    for fold in range(cfg.N_FOLDS):
        print(f"\n--- Fold {fold+1}/{cfg.N_FOLDS} ---")
        scalers[fold] = {}

        train_df = df_images[df_images['fold'] != fold].reset_index(drop=True)
        val_df = df_images[df_images['fold'] == fold].reset_index(drop=True)

        # Fit scalers ONLY on train_df (no data leakage)
        height_scaler = StandardScaler().fit(train_df[['Height_Ave_cm_log']])
        ndvi_scaler = StandardScaler().fit(train_df[['Pre_GSHH_NDVI']])

        # Save scalers
        joblib.dump(height_scaler, cfg.OUTPUT_DIR / f"s1_models/height_scaler_fold{fold}.pkl")
        joblib.dump(ndvi_scaler, cfg.OUTPUT_DIR / f"s1_models/ndvi_scaler_fold{fold}.pkl")
        scalers[fold] = {'Height': height_scaler, 'NDVI': ndvi_scaler}

        # Apply transforms
        train_df['Height_scaled'] = height_scaler.transform(train_df[['Height_Ave_cm_log']])
        val_df['Height_scaled'] = height_scaler.transform(val_df[['Height_Ave_cm_log']])
        train_df['NDVI_scaled'] = ndvi_scaler.transform(train_df[['Pre_GSHH_NDVI']])
        val_df['NDVI_scaled'] = ndvi_scaler.transform(val_df[['Pre_GSHH_NDVI']])

        for task, col in tasks:
            print(f"  Training {task} model...")
            model_path = cfg.OUTPUT_DIR / f"s1_models/{task}_model_fold{fold}.pth"

            train_ds = FullImageAuxDataset(train_df, transform, task_col=col, is_train=True)
            val_ds = FullImageAuxDataset(val_df, transform, task_col=col, is_train=False)

            train_loader = DataLoader(
                train_ds,
                batch_size=cfg.S1_BATCH_SIZE,
                shuffle=True,
                num_workers=cfg.NUM_WORKERS,
                pin_memory=cfg.PIN_MEMORY,
                prefetch_factor=cfg.PREFETCH_FACTOR if cfg.NUM_WORKERS > 0 else None,
                persistent_workers=cfg.PERSISTENT_WORKERS if cfg.NUM_WORKERS > 0 else False
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=cfg.S1_BATCH_SIZE * 2,
                shuffle=False,
                num_workers=cfg.NUM_WORKERS,
                pin_memory=cfg.PIN_MEMORY,
                prefetch_factor=cfg.PREFETCH_FACTOR if cfg.NUM_WORKERS > 0 else None,
                persistent_workers=cfg.PERSISTENT_WORKERS if cfg.NUM_WORKERS > 0 else False
            )

            model = AuxiliaryModel(cfg).to(cfg.DEVICE)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.S1_LR)

            # Use BCE for Crop_Type, MSE for others
            if task == 'Crop_Type':
                criterion = nn.BCEWithLogitsLoss()
            else:
                criterion = nn.MSELoss()

            scaler = torch.cuda.amp.GradScaler(enabled=cfg.USE_AMP)

            best_score = -np.inf
            patience = 0

            for epoch in range(cfg.S1_EPOCHS):
                model.train()
                for (pixel_values, targets) in train_loader:
                    pixel_values, targets = pixel_values.to(cfg.DEVICE), targets.to(cfg.DEVICE)

                    with torch.cuda.amp.autocast(enabled=cfg.USE_AMP):
                        preds = model(pixel_values)
                        loss = criterion(preds, targets)

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                # Validation
                model.eval()
                val_preds = []
                val_labels = []
                with torch.no_grad():
                    for (pixel_values, targets) in val_loader:
                        pixel_values = pixel_values.to(cfg.DEVICE)
                        preds = model(pixel_values)
                        val_preds.append(preds.cpu().numpy())
                        val_labels.append(targets.cpu().numpy())

                val_preds = np.concatenate(val_preds)
                val_labels = np.concatenate(val_labels)

                # Use R2 for regression, Accuracy for classification
                if task == 'Crop_Type':
                    preds_binary = (val_preds > 0).astype(int)
                    score = np.mean(preds_binary == val_labels)
                    metric = "Acc"
                else:
                    score = r2_score(val_labels, val_preds)
                    metric = "R2"

                if (epoch + 1) % 5 == 0:
                    print(f"    Epoch {epoch+1}/{cfg.S1_EPOCHS} - Val {metric}: {score:.4f}")

                if score > best_score:
                    best_score = score
                    patience = 0
                    torch.save(model.state_dict(), model_path)
                else:
                    patience += 1
                    if patience >= cfg.S1_EARLY_STOPPING:
                        print(f"    Early stopping at epoch {epoch+1}.")
                        break
            print(f"  ✓ Saved {task} model. Best {metric}: {best_score:.4f}")

    print("✅ STAGE 1 Complete.")
    return scalers

def run_stage2_oof(cfg, df_images: pd.DataFrame, scalers: dict) -> pd.DataFrame:
    """Generates S2 OOF predictions for each tile, using the correct fold's S1 model.

    Predicts Height, NDVI, and optionally Crop_Type (if cfg.USE_CROP_TYPE).
    """
    print("\n" + "="*60)
    print("🚀 STARTING STAGE 2: OOF Tile Feature Generation")
    print("="*60)

    # Create the tile dataframe (357 images * 8 tiles = 2856 rows)
    tile_rows = []
    for _, img_row in df_images.iterrows():
        for tile_idx in range(cfg.N_TILES):
            tile_row = img_row.copy()
            tile_row['tile_idx'] = tile_idx
            # Add initial dummy targets (for S3 dataset)
            tile_row['Dry_Green_g_tile'] = img_row['Image_Total_Green'] / cfg.N_TILES
            tile_row['Dry_Dead_g_tile'] = img_row['Image_Total_Dead'] / cfg.N_TILES
            tile_row['Dry_Clover_g_tile'] = img_row['Image_Total_Clover'] / cfg.N_TILES
            tile_rows.append(tile_row)
    df_tiles = pd.DataFrame(tile_rows).reset_index(drop=True)
    df_tiles['Pred_Height'] = 0.0
    df_tiles['Pred_NDVI'] = 0.0
    if cfg.USE_CROP_TYPE:
        df_tiles['Pred_Crop_Type'] = 0.0

    # Note: File size is computed on-the-fly in TiledBiomassDataset if cfg.USE_FILE_SIZE is True
    if cfg.USE_FILE_SIZE:
        print("File size will be computed on-the-fly during training (no preprocessing needed)")

    transform = get_transforms(cfg, tile=True) # Use TILE_SIZE

    # Define tasks based on USE_CROP_TYPE
    if cfg.USE_CROP_TYPE:
        tasks = [
            ('Height', 'Height_Ave_cm_log'),
            ('NDVI', 'Pre_GSHH_NDVI'),
            ('Crop_Type', 'Crop_Type')
        ]
    else:
        tasks = [
            ('Height', 'Height_Ave_cm_log'),
            ('NDVI', 'Pre_GSHH_NDVI')
        ]

    for fold in range(cfg.N_FOLDS):
        print(f"\n--- Fold {fold+1}/{cfg.N_FOLDS} (Predicting OOF for {len(df_images[df_images['fold']==fold])} images) ---")
        val_image_df = df_images[df_images['fold'] == fold]
        val_tile_indices = df_tiles[df_tiles['fold'] == fold].index

        val_ds = TiledImageAuxDataset(val_image_df, transform)
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            prefetch_factor=cfg.PREFETCH_FACTOR if cfg.NUM_WORKERS > 0 else None,
            persistent_workers=cfg.PERSISTENT_WORKERS if cfg.NUM_WORKERS > 0 else False
        )

        fold_scalers = scalers[fold]

        for task, col in tasks:
            print(f"  Predicting {task} for {len(val_image_df) * cfg.N_TILES} tiles...")
            model_path = cfg.OUTPUT_DIR / f"s1_models/{task}_model_fold{fold}.pth"
            model = AuxiliaryModel(cfg).to(cfg.DEVICE)
            model.load_state_dict(torch.load(model_path))
            model.eval()

            fold_preds_scaled = []
            with torch.no_grad():
                for stacked_tiles, _ in val_loader:
                    # stacked_tiles shape: (1, 8, C, H, W)
                    tiles_batch = stacked_tiles.squeeze(0).to(cfg.DEVICE) # (8, C, H, W)
                    preds = model(tiles_batch) # (8, 1)
                    fold_preds_scaled.append(preds.cpu().numpy())

            preds_scaled = np.concatenate(fold_preds_scaled).reshape(-1, 1) # (N_tiles, 1)

            # Process predictions based on task
            if task == 'Height':
                scaler = fold_scalers[task]
                preds_unscaled = scaler.inverse_transform(preds_scaled)
                # Apply expm1 to reverse log1p
                preds_final = np.expm1(preds_unscaled.flatten())
                df_tiles.loc[val_tile_indices, 'Pred_Height'] = preds_final
            elif task == 'NDVI':
                scaler = fold_scalers[task]
                preds_unscaled = scaler.inverse_transform(preds_scaled)
                preds_final = preds_unscaled.flatten()
                df_tiles.loc[val_tile_indices, 'Pred_NDVI'] = preds_final
            else:  # Crop_Type
                preds_final = (preds_scaled.flatten() > 0).astype(float)  # Convert logits to 0/1
                df_tiles.loc[val_tile_indices, 'Pred_Crop_Type'] = preds_final

    print("✅ STAGE 2 Complete. `df_tiles` is populated.")
    return df_tiles

def compute_s3_metrics(model, loader, criterion, cfg, val_tile_df):
    """Compute comprehensive metrics for S3 validation."""
    model.eval()

    all_tile_preds = []
    all_tile_targets = []
    all_image_totals = []
    all_image_ids = []
    all_dead_preds = []
    all_dead_labels = []

    total_loss = 0
    total_integral_loss = 0
    total_dead_loss = 0

    with torch.no_grad():
        for (pixel_values, tabular, tile_targets, image_totals, image_ids, dead_labels) in loader:
            pixel_values = pixel_values.to(cfg.DEVICE)
            tabular = tabular.to(cfg.DEVICE)
            image_totals = image_totals.to(cfg.DEVICE)
            image_ids = torch.tensor(image_ids, dtype=torch.long).to(cfg.DEVICE)
            dead_labels = dead_labels.to(cfg.DEVICE)

            tile_preds, dead_logits = model(pixel_values, tabular)
            loss, integral_loss, dead_loss = criterion(
                tile_preds, dead_logits, image_totals, dead_labels, image_ids
            )

            all_tile_preds.append(tile_preds.cpu().numpy())
            all_tile_targets.append(tile_targets.cpu().numpy())
            all_image_totals.append(image_totals.cpu().numpy())
            all_image_ids.append(image_ids.cpu().numpy())
            all_dead_preds.append((torch.sigmoid(dead_logits) > 0.5).float().cpu().numpy())
            all_dead_labels.append(dead_labels.cpu().numpy())

            total_loss += loss.item()
            total_integral_loss += integral_loss.item()
            total_dead_loss += dead_loss.item()

    # Concatenate all predictions
    tile_preds = np.concatenate(all_tile_preds)  # (N_tiles, 3)
    tile_targets = np.concatenate(all_tile_targets)
    image_totals = np.concatenate(all_image_totals)
    image_ids = np.concatenate(all_image_ids)
    dead_preds = np.concatenate(all_dead_preds)
    dead_labels = np.concatenate(all_dead_labels)

    # Compute image-level predictions by summing tiles
    unique_img_ids = np.unique(image_ids)
    img_preds = []
    img_targets = []

    for img_id in unique_img_ids:
        mask = (image_ids == img_id)
        img_preds.append(tile_preds[mask].sum(axis=0))
        img_targets.append(image_totals[mask][0])

    img_preds = np.array(img_preds)  # (N_images, 3)
    img_targets = np.array(img_targets)

    # TileSum MAE
    tile_sum_mae = np.abs(img_preds - img_targets).mean()

    # Leaderboard score (Weighted R²)
    # Competition uses globally weighted R² over all (image, target) pairs
    # Weights: Dry_Green_g (0.1), Dry_Dead_g (0.1), Dry_Clover_g (0.1), GDM_g (0.2), Dry_Total_g (0.5)

    # Expand predictions and targets to include all 5 target types
    # Currently: [Green, Dead, Clover]
    # Need: [Green, Dead, Clover, GDM, Total]
    n_images = len(img_preds)
    expanded_preds = np.zeros((n_images, 5))
    expanded_targets = np.zeros((n_images, 5))

    expanded_preds[:, 0] = img_preds[:, 0]  # Green
    expanded_preds[:, 1] = img_preds[:, 1]  # Dead
    expanded_preds[:, 2] = img_preds[:, 2]  # Clover
    expanded_preds[:, 3] = img_preds[:, 0] + img_preds[:, 2]  # GDM = Green + Clover
    expanded_preds[:, 4] = img_preds.sum(axis=1)  # Total = Green + Dead + Clover

    expanded_targets[:, 0] = img_targets[:, 0]  # Green
    expanded_targets[:, 1] = img_targets[:, 1]  # Dead
    expanded_targets[:, 2] = img_targets[:, 2]  # Clover
    expanded_targets[:, 3] = img_targets[:, 0] + img_targets[:, 2]  # GDM = Green + Clover
    expanded_targets[:, 4] = img_targets.sum(axis=1)  # Total = Green + Dead + Clover

    # Competition weights for each target type
    weights = np.array([0.1, 0.1, 0.1, 0.2, 0.5])  # [Green, Dead, Clover, GDM, Total]

    # Flatten to all (image, target) pairs and apply weights
    y_true = expanded_targets.flatten()  # Shape: (N_images * 5,)
    y_pred = expanded_preds.flatten()
    w = np.tile(weights, n_images)  # Repeat weights for each image

    # Weighted mean
    y_weighted_mean = (w * y_true).sum() / w.sum()

    # Weighted R² = 1 - (Σ w(y - ŷ)²) / (Σ w(y - ȳ_w)²)
    ss_res = (w * (y_true - y_pred) ** 2).sum()
    ss_tot = (w * (y_true - y_weighted_mean) ** 2).sum()
    lb_score = 1 - (ss_res / ss_tot)  # Already positive, higher is better

    # Dead accuracy
    dead_acc = (dead_preds == dead_labels).mean()

    # R² scores
    r2_total = r2_score(img_targets.sum(axis=1), img_preds.sum(axis=1))
    r2_gdm = r2_score(img_targets[:, 0] + img_targets[:, 2], img_preds[:, 0] + img_preds[:, 2])  # Green + Clover
    r2_green = r2_score(img_targets[:, 0], img_preds[:, 0])
    r2_dead = r2_score(img_targets[:, 1], img_preds[:, 1])
    r2_clover = r2_score(img_targets[:, 2], img_preds[:, 2])

    # Tile variation statistics
    tile_variation_mean = tile_preds.mean()
    tile_variation_std = tile_preds.std()
    tile_variation_min = tile_preds.min()
    tile_variation_max = tile_preds.max()

    # Within-image tile variation
    within_img_stds = []
    for img_id in unique_img_ids:
        mask = (image_ids == img_id)
        within_img_stds.append(tile_preds[mask].std())
    within_img_std = np.mean(within_img_stds)

    # Hardest images (highest MAE)
    img_maes = np.abs(img_preds - img_targets).mean(axis=1)
    hardest_indices = np.argsort(img_maes)[::-1][:7]
    hardest_mae_mean = img_maes[hardest_indices].mean()
    hardest_mae_max = img_maes[hardest_indices].max()

    # Build hardest images info
    hardest_images = []
    for idx in hardest_indices:
        img_id = unique_img_ids[idx]
        # Get image_id string from val_tile_df
        img_rows = val_tile_df[val_tile_df['image_idx'] == img_id]
        if len(img_rows) > 0:
            image_id_str = img_rows.iloc[0]['image_id']
        else:
            image_id_str = f"img_{img_id}"

        hardest_images.append({
            'image_id': image_id_str,
            'image_idx': int(img_id),
            'mae': float(img_maes[idx]),
            'pred_green': float(img_preds[idx, 0]),
            'pred_dead': float(img_preds[idx, 1]),
            'pred_clover': float(img_preds[idx, 2]),
            'pred_total': float(img_preds[idx].sum()),
            'true_green': float(img_targets[idx, 0]),
            'true_dead': float(img_targets[idx, 1]),
            'true_clover': float(img_targets[idx, 2]),
            'true_total': float(img_targets[idx].sum()),
        })

    metrics = {
        'total_loss': total_loss / len(loader),
        'integral_loss': total_integral_loss / len(loader),
        'dead_loss': total_dead_loss / len(loader),
        'dead_acc': dead_acc,
        'tile_sum_mae': tile_sum_mae,
        'lb_score': lb_score,
        'r2_total': r2_total,
        'r2_gdm': r2_gdm,
        'r2_green': r2_green,
        'r2_dead': r2_dead,
        'r2_clover': r2_clover,
        'tile_var_mean': tile_variation_mean,
        'tile_var_std': tile_variation_std,
        'tile_var_min': tile_variation_min,
        'tile_var_max': tile_variation_max,
        'within_img_std': within_img_std,
        'hardest_mae_mean': hardest_mae_mean,
        'hardest_mae_max': hardest_mae_max,
        'hardest_images': hardest_images,
    }

    return metrics

def run_stage3(cfg, df_tiles: pd.DataFrame):
    """Trains Stage 3 (Biomass) models using Integral Tiling logic."""
    print("\n" + "="*60)
    print("🚀 STARTING STAGE 3: Integral Biomass Model Training")
    print(f"   Model: {cfg.MODEL_FAMILY} {cfg.MODEL_SIZE}, Device: {cfg.DEVICE}")
    print(f"   Tabular features: {cfg.TABULAR_DIM} dims")
    print("="*60)

    transform = get_transforms(cfg, tile=True) # Use TILE_SIZE

    for fold in range(cfg.N_FOLDS):
        print(f"\n--- Fold {fold+1}/{cfg.N_FOLDS} ---")
        model_path = cfg.OUTPUT_DIR / f"s3_models/s3_model_fold{fold}.pth"

        train_tile_df = df_tiles[df_tiles['fold'] != fold]
        val_tile_df = df_tiles[df_tiles['fold'] == fold]

        print(f"  Train: {len(train_tile_df)} tiles, Val: {len(val_tile_df)} tiles")

        train_ds = TiledBiomassDataset(train_tile_df, transform, use_crop_type=cfg.USE_CROP_TYPE, use_file_size=cfg.USE_FILE_SIZE, is_train=True)
        val_ds = TiledBiomassDataset(val_tile_df, transform, use_crop_type=cfg.USE_CROP_TYPE, use_file_size=cfg.USE_FILE_SIZE, is_train=False)

        train_sampler = ImageGroupedBatchSampler(train_ds, batch_size=cfg.S3_BATCH_SIZE, shuffle=True, n_tiles=cfg.N_TILES)
        val_sampler = ImageGroupedBatchSampler(val_ds, batch_size=cfg.S3_BATCH_SIZE, shuffle=False, n_tiles=cfg.N_TILES)

        # Disable persistent workers for small datasets to avoid hangs
        num_val_images = len(val_tile_df) // cfg.N_TILES
        use_persistent = cfg.PERSISTENT_WORKERS and num_val_images >= 50

        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            prefetch_factor=cfg.PREFETCH_FACTOR if cfg.NUM_WORKERS > 0 else None,
            persistent_workers=use_persistent if cfg.NUM_WORKERS > 0 else False
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_sampler,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            prefetch_factor=cfg.PREFETCH_FACTOR if cfg.NUM_WORKERS > 0 else None,
            persistent_workers=use_persistent if cfg.NUM_WORKERS > 0 else False
        )

        model = BottomUpIntegralModel(cfg).to(cfg.DEVICE)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.S3_MIN_LR,
            weight_decay=cfg.S3_WEIGHT_DECAY
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cfg.S3_EPOCHS - cfg.S3_WARMUP_EPOCHS,
            eta_min=cfg.S3_MIN_LR
        )
        criterion = IntegralLoss()
        scaler = torch.cuda.amp.GradScaler(enabled=cfg.USE_AMP)

        best_mae = np.inf
        best_lb = -np.inf
        patience = 0

        for epoch in range(cfg.S3_EPOCHS):
            # Warmup: Linear increase from min_lr to base_lr
            if epoch < cfg.S3_WARMUP_EPOCHS:
                lr = cfg.S3_MIN_LR + (cfg.S3_BASE_LR - cfg.S3_MIN_LR) * (epoch + 1) / cfg.S3_WARMUP_EPOCHS
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
            # Training
            model.train()
            train_losses = {'total': 0, 'integral': 0, 'dead': 0}
            train_dead_correct = 0
            train_dead_total = 0

            for (pixel_values, tabular, tile_targets, image_totals, image_ids, dead_labels) in train_loader:
                pixel_values = pixel_values.to(cfg.DEVICE)
                tabular = tabular.to(cfg.DEVICE)
                image_totals = image_totals.to(cfg.DEVICE)
                image_ids = torch.tensor(image_ids, dtype=torch.long).to(cfg.DEVICE)
                dead_labels = dead_labels.to(cfg.DEVICE)

                with torch.cuda.amp.autocast(enabled=cfg.USE_AMP):
                    tile_preds, dead_logits = model(pixel_values, tabular)
                    loss, integral_loss, dead_loss = criterion(
                        tile_preds, dead_logits, image_totals, dead_labels, image_ids
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.S3_GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                train_losses['total'] += loss.item()
                train_losses['integral'] += integral_loss.item()
                train_losses['dead'] += dead_loss.item()

                # Dead accuracy
                dead_preds = (torch.sigmoid(dead_logits) > 0.5).float()
                train_dead_correct += (dead_preds == dead_labels).sum().item()
                train_dead_total += dead_labels.numel()

            # Average training losses
            for key in train_losses:
                train_losses[key] /= len(train_loader)
            train_dead_acc = train_dead_correct / train_dead_total

            # Validation metrics
            val_metrics = compute_s3_metrics(model, val_loader, criterion, cfg, val_tile_df)

            # Get current LR
            current_lr = optimizer.param_groups[0]['lr']

            # Print metrics every epoch
            print(f"\nEpoch {epoch+1:3d} - LR: {current_lr:.2e}")
            print(f"  Train: IntegralLoss={train_losses['integral']:.4f}, TotalLoss={train_losses['total']:.4f}, "
                  f"DeadLoss={train_losses['dead']:.4f}, DeadAcc={train_dead_acc:.2f}")
            print(f"  Val: LB={val_metrics['lb_score']:.4f}, TileSum_MAE={val_metrics['tile_sum_mae']:.2f}g")
            print(f"  Tile Variation - Mean: {val_metrics['tile_var_mean']:.2f}g, "
                  f"Std: {val_metrics['tile_var_std']:.2f}g, "
                  f"Range: [{val_metrics['tile_var_min']:.2f}, {val_metrics['tile_var_max']:.2f}]g, "
                  f"Within-Image Std: {val_metrics['within_img_std']:.2f}g")
            print(f"  R²: Total={val_metrics['r2_total']:.3f}, GDM={val_metrics['r2_gdm']:.3f}, "
                  f"Green={val_metrics['r2_green']:.3f}, Dead={val_metrics['r2_dead']:.3f}, "
                  f"Clover={val_metrics['r2_clover']:.3f}")
            print(f"  ✓ 7 hardest images (mean MAE: {val_metrics['hardest_mae_mean']:.2f}g, "
                  f"max: {val_metrics['hardest_mae_max']:.2f}g)")

            # Save best model based on MAE
            if val_metrics['tile_sum_mae'] < best_mae:
                best_mae = val_metrics['tile_sum_mae']
                best_lb = val_metrics['lb_score']
                patience = 0
                torch.save(model.state_dict(), model_path)

                # Save hardest images JSON
                hardest_json_path = cfg.OUTPUT_DIR / f"s3_models/hardest_images_fold{fold}.json"
                hardest_data = {
                    'fold': fold,
                    'epoch': epoch + 1,
                    'best_mae': float(best_mae),
                    'best_lb': float(best_lb),
                    'hardest_images': val_metrics['hardest_images']
                }
                with open(hardest_json_path, 'w') as f:
                    json.dump(hardest_data, f, indent=2)

                print(f"  ✓ Best model saved (TileSum_MAE: {best_mae:.2f}g, LB: {best_lb:.4f})")
                print(f"  ✓ Saved hardest images to {hardest_json_path.name}")
            else:
                patience += 1
                if patience >= cfg.S3_EARLY_STOPPING:
                    print(f"  Early stopping at epoch {epoch+1}.")
                    break

            # Step scheduler after warmup phase
            if epoch >= cfg.S3_WARMUP_EPOCHS:
                scheduler.step()

        print(f"\n  ✓ Fold {fold+1} Complete - Best TileSum_MAE: {best_mae:.2f}g, Best LB: {best_lb:.4f}")

    print("\n✅ STAGE 3 Complete.")

def run_inference(cfg, scalers: dict):
    """Runs final inference using the Matched P1/P3 Fold logic.

    Handles both crop and non-crop modes based on cfg.USE_CROP_TYPE.
    """
    print("\n" + "="*60)
    print("🚀 STARTING INFERENCE: Matched P1/P3 Fold Strategy")
    print("="*60)

    test_df_long = pd.read_csv(cfg.BASE_PATH / 'test.csv')
    test_df_images = test_df_long[['image_path']].drop_duplicates().reset_index(drop=True)
    test_df_images['image_id'] = test_df_images['image_path'].apply(lambda x: x.split('/')[-1].replace('.jpg', ''))
    test_df_images['image_path'] = test_df_images['image_path'].apply(lambda x: cfg.BASE_PATH / x)
    test_df_images['image_idx'] = range(len(test_df_images))  # Numeric index for loss computation

    print(f"Found {len(test_df_images)} test images.")

    transform_s1 = get_transforms(cfg, tile=False)
    transform_s3 = get_transforms(cfg, tile=True)

    all_p3_fold_preds = []

    for fold in range(cfg.N_FOLDS):
        print(f"\n--- Processing Fold {fold+1}/{cfg.N_FOLDS} ---")

        # --- P1: Predict Aux Features ---
        print("  Running P1 (Aux) prediction...")
        p1_model_h = AuxiliaryModel(cfg).to(cfg.DEVICE)
        p1_model_n = AuxiliaryModel(cfg).to(cfg.DEVICE)

        p1_model_h.load_state_dict(torch.load(cfg.OUTPUT_DIR / f"s1_models/Height_model_fold{fold}.pth"))
        p1_model_n.load_state_dict(torch.load(cfg.OUTPUT_DIR / f"s1_models/NDVI_model_fold{fold}.pth"))
        p1_model_h.eval()
        p1_model_n.eval()

        if cfg.USE_CROP_TYPE:
            p1_model_c = AuxiliaryModel(cfg).to(cfg.DEVICE)
            p1_model_c.load_state_dict(torch.load(cfg.OUTPUT_DIR / f"s1_models/Crop_Type_model_fold{fold}.pth"))
            p1_model_c.eval()

        s2_ds = TiledImageAuxDataset(test_df_images, transform_s1)
        s2_loader = DataLoader(
            s2_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            prefetch_factor=cfg.PREFETCH_FACTOR if cfg.NUM_WORKERS > 0 else None,
            persistent_workers=cfg.PERSISTENT_WORKERS if cfg.NUM_WORKERS > 0 else False
        )

        p1_height_preds = []
        p1_ndvi_preds = []
        if cfg.USE_CROP_TYPE:
            p1_crop_preds = []

        with torch.no_grad():
            for stacked_tiles, _ in s2_loader:
                tiles_batch = stacked_tiles.squeeze(0).to(cfg.DEVICE)
                preds_h = p1_model_h(tiles_batch)
                preds_n = p1_model_n(tiles_batch)
                p1_height_preds.append(preds_h.cpu().numpy())
                p1_ndvi_preds.append(preds_n.cpu().numpy())

                if cfg.USE_CROP_TYPE:
                    preds_c = p1_model_c(tiles_batch)
                    p1_crop_preds.append(preds_c.cpu().numpy())

        p1_height_preds = np.concatenate(p1_height_preds).reshape(-1, 1)
        p1_ndvi_preds = np.concatenate(p1_ndvi_preds).reshape(-1, 1)
        if cfg.USE_CROP_TYPE:
            p1_crop_preds = np.concatenate(p1_crop_preds).reshape(-1, 1)

        # Unscale using this fold's scalers
        p1_height_preds = np.expm1(scalers[fold]['Height'].inverse_transform(p1_height_preds))
        p1_ndvi_preds = scalers[fold]['NDVI'].inverse_transform(p1_ndvi_preds)
        if cfg.USE_CROP_TYPE:
            p1_crop_preds = (p1_crop_preds > 0).astype(float)

        # Create test tile dataframe *for this fold*
        test_tile_rows = []
        for i, img_row in test_df_images.iterrows():
            for tile_idx in range(cfg.N_TILES):
                row_data = {
                    'image_idx': img_row['image_idx'],
                    'image_path': img_row['image_path'],
                    'tile_idx': tile_idx,
                    'Pred_Height': p1_height_preds[i * cfg.N_TILES + tile_idx][0],
                    'Pred_NDVI': p1_ndvi_preds[i * cfg.N_TILES + tile_idx][0],
                    'Image_Total_Green': 0, 'Image_Total_Dead': 0, 'Image_Total_Clover': 0,
                    'Dry_Green_g_tile': 0, 'Dry_Dead_g_tile': 0, 'Dry_Clover_g_tile': 0,
                }
                if cfg.USE_CROP_TYPE:
                    row_data['Pred_Crop_Type'] = p1_crop_preds[i * cfg.N_TILES + tile_idx][0]
                test_tile_rows.append(row_data)
        test_df_tiles_fold = pd.DataFrame(test_tile_rows)

        # Note: File size is computed on-the-fly in TiledBiomassDataset if cfg.USE_FILE_SIZE is True

        # --- P3: Predict Biomass ---
        print("  Running P3 (Biomass) prediction...")
        p3_model = BottomUpIntegralModel(cfg).to(cfg.DEVICE)
        p3_model.load_state_dict(torch.load(cfg.OUTPUT_DIR / f"s3_models/s3_model_fold{fold}.pth"))
        p3_model.eval()

        s3_ds = TiledBiomassDataset(test_df_tiles_fold, transform_s3, use_crop_type=cfg.USE_CROP_TYPE, use_file_size=cfg.USE_FILE_SIZE, is_train=False)
        s3_loader = DataLoader(
            s3_ds,
            batch_size=cfg.S3_BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            prefetch_factor=cfg.PREFETCH_FACTOR if cfg.NUM_WORKERS > 0 else None,
            persistent_workers=cfg.PERSISTENT_WORKERS if cfg.NUM_WORKERS > 0 else False
        )

        p3_preds_fold = []
        with torch.no_grad():
            for (pixel_values, tabular, _, _, _, _) in s3_loader:
                pixel_values = pixel_values.to(cfg.DEVICE)
                tabular = tabular.to(cfg.DEVICE)
                tile_preds, _ = p3_model(pixel_values, tabular)
                p3_preds_fold.append(tile_preds.cpu().numpy())

        all_p3_fold_preds.append(np.concatenate(p3_preds_fold))

    # --- Ensemble & Aggregate ---
    print("\nEnsembling predictions...")
    final_tile_preds = np.mean(all_p3_fold_preds, axis=0) # (N_test_tiles, 3)
    final_tile_preds = np.clip(final_tile_preds, 0, None)

    # Use the last fold's test_df_tiles_fold for structure
    test_df_tiles_final = test_df_tiles_fold[['image_idx']].copy()
    test_df_tiles_final['id'] = test_df_images.loc[test_df_tiles_final['image_idx'], 'image_id'].values
    test_df_tiles_final['Pred_Green'] = final_tile_preds[:, 0]
    test_df_tiles_final['Pred_Dead'] = final_tile_preds[:, 1]
    test_df_tiles_final['Pred_Clover'] = final_tile_preds[:, 2]

    # Sum tiles to get image-level predictions
    df_agg = test_df_tiles_final.groupby('image_idx').agg({
        'id': 'first',
        'Pred_Green': 'sum',
        'Pred_Dead': 'sum',
        'Pred_Clover': 'sum'
    }).reset_index()

    df_agg['Dry_Total_g'] = df_agg['Pred_Green'] + df_agg['Pred_Dead'] + df_agg['Pred_Clover']
    df_agg['GDM_g'] = df_agg['Pred_Green'] + df_agg['Pred_Clover']

    # Create submission file
    submission_rows = []
    for _, row in df_agg.iterrows():
        sample_id = row['id']
        submission_rows.append({'sample_id': f"{sample_id}__Dry_Clover_g", 'target': row['Pred_Clover']})
        submission_rows.append({'sample_id': f"{sample_id}__Dry_Dead_g", 'target': row['Pred_Dead']})
        submission_rows.append({'sample_id': f"{sample_id}__Dry_Green_g", 'target': row['Pred_Green']})
        submission_rows.append({'sample_id': f"{sample_id}__Dry_Total_g", 'target': row['Dry_Total_g']})
        submission_rows.append({'sample_id': f"{sample_id}__GDM_g", 'target': row['GDM_g']})

    submission_df = pd.DataFrame(submission_rows)
    submission_path = cfg.OUTPUT_DIR / "submission.csv"
    submission_df.to_csv(submission_path, index=False)

    print(f"✅ INFERENCE Complete. Submission saved to: {submission_path}")
