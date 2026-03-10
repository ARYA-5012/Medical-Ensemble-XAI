"""
Custom PyTorch Dataset for CheXpert medical image classification.

Supports:
- CheXpert-specific structure (separate train.csv / valid.csv)
- Multi-label classification with uncertainty labels (-1)
- Frontal-only filtering (removes lateral views)
- Path prefix stripping (CheXpert paths start with "CheXpert-v1.0-small/")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.augmentation import get_transforms
from src.data.preprocessing import load_image, apply_clahe

logger = logging.getLogger(__name__)


class MedicalImageDataset(Dataset):
    """Dataset for multi-label medical image classification.

    Parameters
    ----------
    csv_path : str | Path
        Path to CSV file containing image paths and labels.
    image_dir : str | Path
        Root directory for images. For CheXpert, this is the
        parent of ``CheXpert-v1.0-small/``.
    label_cols : list[str]
        Column names for disease labels.
    image_col : str
        Column name containing image paths.
    transform : callable | None
        Albumentations transform pipeline.
    uncertainty_policy : str
        How to handle ``-1`` (uncertain) labels:
        - ``"ones"`` → treat as positive (CheXpert U-Ones policy)
        - ``"zeros"`` → treat as negative
        - ``"ignore"`` → set to 0 (mask out in loss computation)
    use_clahe : bool
        Apply CLAHE before augmentation.
    image_size : int
        Target image size.
    frontal_only : bool
        If True, filter to frontal views only (recommended for CheXpert).
    path_prefix_strip : str | None
        Prefix to strip from image paths in the CSV. CheXpert paths
        start with ``"CheXpert-v1.0-small/"`` — set this if your
        ``image_dir`` already points to that directory.
    """

    def __init__(
        self,
        csv_path: str | Path,
        image_dir: str | Path,
        label_cols: List[str],
        image_col: str = "Path",
        transform=None,
        uncertainty_policy: str = "ones",
        use_clahe: bool = True,
        image_size: int = 384,
        frontal_only: bool = False,
        path_prefix_strip: Optional[str] = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.label_cols = label_cols
        self.image_col = image_col
        self.transform = transform
        self.uncertainty_policy = uncertainty_policy
        self.use_clahe = use_clahe
        self.image_size = image_size
        self.path_prefix_strip = path_prefix_strip

        # Load and validate CSV
        self.df = pd.read_csv(csv_path)
        self._validate_csv()

        # CheXpert-specific: filter to frontal views only
        if frontal_only and "Frontal/Lateral" in self.df.columns:
            before = len(self.df)
            self.df = self.df[self.df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)
            logger.info(f"Frontal-only filter: {before} → {len(self.df)} images")

        # Strip path prefix if needed
        if self.path_prefix_strip:
            self.df[self.image_col] = self.df[self.image_col].str.replace(
                self.path_prefix_strip, "", n=1
            )

        # Handle uncertainty labels (-1)
        self._handle_uncertainty_labels()

        logger.info(
            f"Dataset loaded: {len(self.df)} images, "
            f"{len(self.label_cols)} classes, "
            f"uncertainty_policy={uncertainty_policy}"
        )

    def _validate_csv(self) -> None:
        """Ensure required columns exist."""
        missing = set(self.label_cols) - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing label columns in CSV: {missing}")
        if self.image_col not in self.df.columns:
            raise ValueError(f"Image column '{self.image_col}' not found in CSV")

    def _handle_uncertainty_labels(self) -> None:
        """Replace -1 labels according to the uncertainty policy."""
        for col in self.label_cols:
            if self.uncertainty_policy == "ones":
                self.df[col] = self.df[col].replace(-1, 1)
            elif self.uncertainty_policy == "zeros":
                self.df[col] = self.df[col].replace(-1, 0)
            elif self.uncertainty_policy == "ignore":
                self.df[col] = self.df[col].replace(-1, 0)
            # Fill remaining NaN (unmentioned in CheXpert = negative)
            self.df[col] = self.df[col].fillna(0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        # Load image
        image_path = self.image_dir / row[self.image_col]
        image = load_image(image_path, target_size=self.image_size)

        if self.use_clahe:
            image = apply_clahe(image)

        # Labels
        labels = torch.tensor(
            row[self.label_cols].values.astype(np.float32),
            dtype=torch.float32,
        )

        # Apply transforms
        if self.transform is not None:
            augmented = self.transform(image=image)
            image_tensor = augmented["image"]
        else:
            # Fallback: simple tensor conversion
            image_tensor = torch.from_numpy(
                image.astype(np.float32).transpose(2, 0, 1) / 255.0
            )

        return {
            "image": image_tensor,
            "labels": labels,
            "path": str(image_path),
        }


# ── CheXpert-specific dataloader factory ─────────────────────────────────────

def get_chexpert_dataloaders(
    train_csv: str | Path,
    valid_csv: str | Path,
    image_dir: str | Path,
    label_cols: List[str],
    image_col: str = "Path",
    batch_size: int = 16,
    image_size: int = 384,
    use_clahe: bool = True,
    uncertainty_policy: str = "ones",
    frontal_only: bool = True,
    train_val_split: float = 0.9,
    num_workers: int = 4,
    config: Optional[Dict[str, Any]] = None,
    path_prefix_strip: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create CheXpert train, validation, and test DataLoaders.

    CheXpert has a separate ``valid.csv`` (234 hand-labeled images)
    which we use as the **test set**. The ``train.csv`` is split
    into train and validation subsets.

    Parameters
    ----------
    train_csv : str | Path
        Path to CheXpert ``train.csv``.
    valid_csv : str | Path
        Path to CheXpert ``valid.csv`` (used as test set).
    image_dir : str | Path
        Root image directory.
    label_cols : list[str]
        Disease label column names (5 competition classes).
    image_col : str
        Column with image paths.
    batch_size : int
        Batch size.
    image_size : int
        Target image size.
    use_clahe : bool
        Apply CLAHE preprocessing.
    uncertainty_policy : str
        How to handle uncertain (-1) labels.
    frontal_only : bool
        Filter to frontal views only.
    train_val_split : float
        Fraction of train.csv to use for training (rest = validation).
    num_workers : int
        DataLoader workers.
    config : dict | None
        Augmentation config.
    path_prefix_strip : str | None
        Prefix to strip from image paths.

    Returns
    -------
    tuple[DataLoader, DataLoader, DataLoader]
        ``(train_loader, val_loader, test_loader)``
    """
    import tempfile

    # ── Split train.csv → train + validation ────────────────────────
    df_train_full = pd.read_csv(train_csv)

    # Filter frontal-only before splitting
    if frontal_only and "Frontal/Lateral" in df_train_full.columns:
        df_train_full = df_train_full[
            df_train_full["Frontal/Lateral"] == "Frontal"
        ].reset_index(drop=True)

    # Shuffle and split
    n = len(df_train_full)
    indices = np.random.RandomState(42).permutation(n)
    train_end = int(n * train_val_split)

    train_df = df_train_full.iloc[indices[:train_end]].reset_index(drop=True)
    val_df = df_train_full.iloc[indices[train_end:]].reset_index(drop=True)

    # Save split CSVs
    tmp_dir = Path(tempfile.mkdtemp())
    train_split_csv = tmp_dir / "train_split.csv"
    val_split_csv = tmp_dir / "val_split.csv"
    train_df.to_csv(train_split_csv, index=False)
    val_df.to_csv(val_split_csv, index=False)

    # ── Build transforms ─────────────────────────────────────────────
    aug_config = config or {}
    aug_config["image_size"] = image_size

    train_transforms = get_transforms("train", aug_config)
    val_transforms = get_transforms("val", aug_config)

    # ── Create datasets ──────────────────────────────────────────────
    common_kwargs = dict(
        image_dir=image_dir,
        label_cols=label_cols,
        image_col=image_col,
        uncertainty_policy=uncertainty_policy,
        use_clahe=use_clahe,
        image_size=image_size,
        frontal_only=False,  # Already filtered above
        path_prefix_strip=path_prefix_strip,
    )

    train_ds = MedicalImageDataset(
        csv_path=train_split_csv,
        transform=train_transforms,
        **common_kwargs,
    )
    val_ds = MedicalImageDataset(
        csv_path=val_split_csv,
        transform=val_transforms,
        **common_kwargs,
    )
    test_ds = MedicalImageDataset(
        csv_path=valid_csv,  # CheXpert valid.csv = our test set
        transform=val_transforms,
        frontal_only=frontal_only,
        image_dir=image_dir,
        label_cols=label_cols,
        image_col=image_col,
        uncertainty_policy="ones",  # valid.csv has no -1 labels
        use_clahe=use_clahe,
        image_size=image_size,
        path_prefix_strip=path_prefix_strip,
    )

    # ── Create DataLoaders ───────────────────────────────────────────
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    logger.info(
        f"CheXpert DataLoaders: train={len(train_ds)}, "
        f"val={len(val_ds)}, test={len(test_ds)}"
    )
    return train_loader, val_loader, test_loader


# ── Generic factory (backward compatible) ────────────────────────────────────

def get_dataloaders(
    csv_path: str | Path,
    image_dir: str | Path,
    label_cols: List[str],
    image_col: str = "Path",
    batch_size: int = 16,
    image_size: int = 384,
    use_clahe: bool = True,
    uncertainty_policy: str = "ones",
    train_split: float = 0.8,
    val_split: float = 0.1,
    num_workers: int = 4,
    config: Optional[Dict[str, Any]] = None,
    frontal_only: bool = False,
    path_prefix_strip: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders (generic).

    For CheXpert, prefer ``get_chexpert_dataloaders()`` which handles
    the separate train/valid CSV structure.
    """
    df = pd.read_csv(csv_path)

    # Filter frontal-only
    if frontal_only and "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)

    n = len(df)
    indices = np.random.permutation(n)
    train_end = int(n * train_split)
    val_end = int(n * (train_split + val_split))

    import tempfile
    tmp_dir = Path(tempfile.mkdtemp())

    for split_name, split_indices in [
        ("train", indices[:train_end]),
        ("val", indices[train_end:val_end]),
        ("test", indices[val_end:]),
    ]:
        df.iloc[split_indices].reset_index(drop=True).to_csv(
            tmp_dir / f"{split_name}.csv", index=False,
        )

    aug_config = config or {}
    aug_config["image_size"] = image_size
    train_transforms = get_transforms("train", aug_config)
    val_transforms = get_transforms("val", aug_config)

    common = dict(
        image_dir=image_dir, label_cols=label_cols, image_col=image_col,
        uncertainty_policy=uncertainty_policy, use_clahe=use_clahe,
        image_size=image_size, frontal_only=False,
        path_prefix_strip=path_prefix_strip,
    )

    train_ds = MedicalImageDataset(tmp_dir / "train.csv", transform=train_transforms, **common)
    val_ds = MedicalImageDataset(tmp_dir / "val.csv", transform=val_transforms, **common)
    test_ds = MedicalImageDataset(tmp_dir / "test.csv", transform=val_transforms, **common)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    logger.info(f"DataLoaders: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return train_loader, val_loader, test_loader
