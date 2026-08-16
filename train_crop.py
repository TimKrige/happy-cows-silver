#!/usr/bin/env python
# coding: utf-8

"""
🚀 Unified Training & Inference Pipeline (WITH Crop_Type)

This script synthesizes the advanced "Integral Tiling" logic from the
provided notebooks while correcting all identified flaws:

1.  **Model Selectable**: Use `--model-family` ('dino' or 'convnext')
2.  **Correct Folds**: Uses `StratifiedKFold` on binned log-height (fixes EDA issue).
3.  **No Scaler Leak**: `StandardScaler` is fit *inside* each fold.
4.  **Log Transform**: Applies `np.log1p` to skewed height data.
5.  **Bottom-Up Integral Loss**: Trains Stage 3 by summing tile predictions
    and comparing against the image-level total (log-space MSE).
6.  **Matched P1/P3 Inference**: Uses the correct OOF pairing for test predictions.
7.  **Crop Type Feature**: Includes Crop_Type as additional tabular feature (Lucerne=1, other=0)
"""

import argparse
import os
import warnings
import joblib

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Import shared modules
from happy_cows.config import CFG
from happy_cows.utils import seed_everything
from happy_cows.training import load_data, run_stage1, run_stage2_oof, run_stage3, run_inference

# ======================================================================================
# ✅ Main Execution
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="CSIRO Biomass Training Pipeline (With Crop)")
    parser.add_argument(
        '--model-family',
        type=str,
        default='dino',
        choices=['dino', 'convnext'],
        help="Model family to use: 'dino' or 'convnext'"
    )
    parser.add_argument(
        '--model-size',
        type=str,
        default='small',
        choices=['small', 'base', 'large'],
        help="Model size: 'small', 'base', or 'large'"
    )
    parser.add_argument(
        '--skip-s1', action='store_true', help="Skip Stage 1 training"
    )
    parser.add_argument(
        '--skip-s3', action='store_true', help="Skip Stage 3 training"
    )
    parser.add_argument(
        '--run-inference-only', action='store_true', help="Skip all training, run inference only"
    )
    parser.add_argument(
        '--use-state-folds', action='store_true', help="Use State-based folds instead of stratified height folds (faster for testing)"
    )

    args = parser.parse_args()

    # IMPORTANT: Set USE_CROP_TYPE to True for this script
    args.use_crop_type = True

    # Update config from args
    CFG.update(args)

    print("="*60)
    print("🚀 STARTING PIPELINE (With Crop Type)")
    print(f"   Family: {CFG.MODEL_FAMILY}, Size: {CFG.MODEL_SIZE}")
    print(f"   Tabular Dim: {CFG.TABULAR_DIM} (Height, NDVI, Crop_Type)")
    print(f"   Fold Strategy: {'State-based' if args.use_state_folds else 'StratifiedKFold'}")
    print(f"   Output Dir: {CFG.OUTPUT_DIR}")
    print("="*60)

    seed_everything(CFG.RANDOM_SEED)

    # --- Load Data & Create Folds ---
    df_images = load_data(CFG, use_state_folds=args.use_state_folds)

    # --- Run Training Stages ---
    scalers = {}
    if args.run_inference_only:
        print("--- SKIPPING ALL TRAINING (inference only) ---")
        # Load scalers from disk
        for fold in range(CFG.N_FOLDS):
            scalers[fold] = {
                'Height': joblib.load(CFG.OUTPUT_DIR / f"s1_models/height_scaler_fold{fold}.pkl"),
                'NDVI': joblib.load(CFG.OUTPUT_DIR / f"s1_models/ndvi_scaler_fold{fold}.pkl"),
            }
    else:
        if args.skip_s1:
            print("--- SKIPPING STAGE 1 ---")
            # Load scalers from disk
            for fold in range(CFG.N_FOLDS):
                scalers[fold] = {
                    'Height': joblib.load(CFG.OUTPUT_DIR / f"s1_models/height_scaler_fold{fold}.pkl"),
                    'NDVI': joblib.load(CFG.OUTPUT_DIR / f"s1_models/ndvi_scaler_fold{fold}.pkl"),
                }
        else:
            scalers = run_stage1(CFG, df_images)

        # S2 must run unless S3 is also skipped
        if not args.skip_s3:
            df_tiles = run_stage2_oof(CFG, df_images, scalers)
            run_stage3(CFG, df_tiles)
        else:
            print("--- SKIPPING STAGE 3 ---")

    # --- Run Inference ---
    run_inference(CFG, scalers)

    print("\n" + "="*60)
    print("🎉 PIPELINE COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
