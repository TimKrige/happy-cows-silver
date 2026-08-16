#!/usr/bin/env python
# coding: utf-8

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from PIL import Image
from io import BytesIO

# ======================================================================================
# ✅ Dataset & Sampler Definitions
# ======================================================================================

class FullImageAuxDataset(Dataset):
    """S1 Dataset: Loads representative tiles (500px) to train aux models."""
    def __init__(self, df, transform, task_col, is_train=False):
        self.df = df
        self.transform = transform
        self.task_col = task_col
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['s1_image_path']).convert('RGB')

        if self.is_train and torch.rand(1).item() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        pixel_values = self.transform(img)
        target = torch.tensor(row[self.task_col], dtype=torch.float32).unsqueeze(0)

        return pixel_values, target

class TiledImageAuxDataset(Dataset):
    """S2 Dataset: Loads a FULL image, creates 8 tiles, returns batch of tiles."""
    def __init__(self, df, transform):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _create_tiles(self, img):
        w, h = img.size
        half_w = w // 2
        left_half = img.crop((0, 0, half_w, h))
        right_half = img.crop((half_w, 0, w, h))
        tiles = []
        for half in [left_half, right_half]:
            half_w, half_h = half.size
            tile_w, tile_h = half_w // 2, half_h // 2
            for i in range(2):
                for j in range(2):
                    tile = half.crop((j*tile_w, i*tile_h, (j+1)*tile_w, (i+1)*tile_h))
                    tiles.append(tile)
        return tiles

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['image_path']).convert('RGB')
        tiles = self._create_tiles(img)

        tile_tensors = [self.transform(tile) for tile in tiles]
        stacked_tiles = torch.stack(tile_tensors) # (8, C, H, W)

        return stacked_tiles, row['image_id']

class TiledBiomassDataset(Dataset):
    """S3 Dataset: Loads a SINGLE tile and its S2 (OOF) features.

    NOTE: Automatically handles both crop and non-crop modes based on available columns.
    """
    def __init__(self, df, transform, use_crop_type=False, use_file_size=False, is_train=False):
        self.df = df
        self.transform = transform
        self.use_crop_type = use_crop_type
        self.use_file_size = use_file_size
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def _create_tile(self, img, tile_idx):
        w, h = img.size
        half_w = w // 2

        # Determine which half
        if tile_idx < 4: # Left half
            half = img.crop((0, 0, half_w, h))
            tile_in_half = tile_idx
        else: # Right half
            half = img.crop((half_w, 0, w, h))
            tile_in_half = tile_idx - 4

        half_w, half_h = half.size
        tile_w, tile_h = half_w // 2, half_h // 2

        i = tile_in_half // 2 # row
        j = tile_in_half % 2  # col

        return half.crop((j*tile_w, i*tile_h, (j+1)*tile_w, (i+1)*tile_h))

    def _get_tile_filesize(self, tile, quality=95):
        """Compute compressed JPEG file size of tile in memory."""
        buffer = BytesIO()
        tile.save(buffer, format='JPEG', quality=quality)
        file_size = buffer.tell()
        buffer.close()
        return file_size

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['image_path']).convert('RGB')

        if self.is_train and torch.rand(1).item() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        tile = self._create_tile(img, row['tile_idx'])
        pixel_values = self.transform(tile)

        # S2 OOF predictions as tabular features
        # Build feature list based on enabled features
        tabular_features = [row['Pred_Height'], row['Pred_NDVI']]
        if self.use_crop_type:
            tabular_features.append(row['Pred_Crop_Type'])
        if self.use_file_size:
            # Compute file size on-the-fly (in RAM, no disk writes)
            file_size = self._get_tile_filesize(tile)
            file_size_log = np.log1p(file_size)
            tabular_features.append(file_size_log)
        tabular = torch.tensor(tabular_features, dtype=torch.float32)

        # Image-level totals (for constraint loss)
        image_totals = torch.tensor([
            row['Image_Total_Green'],
            row['Image_Total_Dead'],
            row['Image_Total_Clover']
        ], dtype=torch.float32)

        # Dummy tile-level targets (not used in loss, but good for metrics)
        tile_targets = torch.tensor([
            row['Dry_Green_g_tile'],
            row['Dry_Dead_g_tile'],
            row['Dry_Clover_g_tile']
        ], dtype=torch.float32)

        # Auxiliary dead label
        dead_label = torch.tensor(
            [1.0 if row['Dry_Dead_g_tile'] > 1.0 else 0.0],
            dtype=torch.float32
        )

        return (
            pixel_values,
            tabular,
            tile_targets,
            image_totals,
            row['image_idx'],  # Numeric index for loss computation
            dead_label
        )

class ImageGroupedBatchSampler(Sampler):
    """Ensures all 8 tiles from an image are in the same batch."""
    def __init__(self, dataset: TiledBiomassDataset, batch_size: int, shuffle: bool, n_tiles: int = 8):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_tiles = n_tiles

        assert self.batch_size % self.n_tiles == 0, \
            f"Batch size {self.batch_size} must be divisible by N_TILES {self.n_tiles}"

        self.images_per_batch = self.batch_size // self.n_tiles
        self.num_images = len(self.dataset) // self.n_tiles
        self.image_ids = np.arange(self.num_images)

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.image_ids)

        for i in range(0, self.num_images, self.images_per_batch):
            batch_image_ids = self.image_ids[i : i + self.images_per_batch]

            if len(batch_image_ids) < self.images_per_batch:
                continue # Drop last

            batch_indices = []
            for img_id in batch_image_ids:
                start_idx = img_id * self.n_tiles
                batch_indices.extend(range(start_idx, start_idx + self.n_tiles))
            yield batch_indices

    def __len__(self):
        return self.num_images // self.images_per_batch
