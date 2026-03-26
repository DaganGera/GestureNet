"""
Dataset loader for the LeapGestRecog dataset.

Expects folder structure:
    {root}/{subject_id}/{gesture_class}/frame_*.png

where subject_id is a 2-digit numeric string (00-09) and gesture_class
is one of the 10 gesture folders (e.g. 01_palm, 02_l, ..., 10_down).
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

logger = logging.getLogger(__name__)

# Default dataset root relative to this file's parent (project root)
_DEFAULT_ROOT = (
    Path(__file__).resolve().parent.parent
    / "leapGestRecog"
    / "leapgestrecog"
    / "leapGestRecog"
)


class LeapGestRecogDataset(Dataset):
    """Custom Dataset for the LeapGestRecog hand gesture dataset.

    Walks a two-level hierarchy (subject -> gesture_class) and collects
    all PNG frames along with their integer class labels.

    Args:
        root_dir: Path to the directory that contains the subject folders
                  (e.g. 00, 01, ..., 09).
    """

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transforms.Compose(
            [
                transforms.Resize((64, 64)),
                transforms.ToTensor(),  # scales uint8 [0,255] -> float [0,1]
            ]
        )

        # Collect sorted unique class names across all subjects
        class_name_set: set = set()
        for subject_dir in self._subject_dirs():
            for gesture_dir in sorted(subject_dir.iterdir()):
                if gesture_dir.is_dir():
                    class_name_set.add(gesture_dir.name)

        self.class_names: List[str] = sorted(class_name_set)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        # Build (image_path, label) sample list
        self.samples: List[Tuple[Path, int]] = []
        for subject_dir in self._subject_dirs():
            for gesture_dir in sorted(subject_dir.iterdir()):
                if not gesture_dir.is_dir():
                    continue
                label = self.class_to_idx[gesture_dir.name]
                for img_path in sorted(gesture_dir.glob("frame_*.png")):
                    self.samples.append((img_path, label))

        if not self.samples:
            raise RuntimeError(
                f"No samples found under '{self.root_dir}'. "
                "Check that the dataset root points to the folder containing "
                "subject directories (00-09)."
            )

        logger.info(
            "Loaded %d samples across %d classes from '%s'",
            len(self.samples),
            len(self.class_names),
            self.root_dir,
        )

    def _subject_dirs(self) -> List[Path]:
        """Return sorted subject directories (2-digit numeric folder names only)."""
        return sorted(
            d
            for d in self.root_dir.iterdir()
            if d.is_dir() and d.name.isdigit() and len(d.name) == 2
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("L")  # grayscale
        tensor = self.transform(image)
        return tensor, label


def get_data_loaders(
    root_dir: Optional[str] = None,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Build train and validation DataLoaders from the LeapGestRecog dataset.

    Args:
        root_dir: Path to the dataset root (containing subject folders 00-09).
                  Defaults to the standard nested path relative to the project root.
        batch_size: Number of samples per batch (default 32).
        seed: Random seed for reproducible train/val split (default 42).

    Returns:
        Tuple of (train_loader, val_loader, class_names).
    """
    root = Path(root_dir) if root_dir else _DEFAULT_ROOT
    dataset = LeapGestRecogDataset(root)

    total = len(dataset)
    val_size = int(total * 0.2)
    train_size = total - val_size

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(
        "Split: %d train batches, %d val batches (batch_size=%d)",
        len(train_loader),
        len(val_loader),
        batch_size,
    )

    return train_loader, val_loader, dataset.class_names


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    train_loader, val_loader, class_names = get_data_loaders()

    print(f"\nClass names ({len(class_names)}): {class_names}")
    print(f"Train batches : {len(train_loader)}")
    print(f"Val batches   : {len(val_loader)}")
    print(f"Train samples : {len(train_loader.dataset)}")
    print(f"Val samples   : {len(val_loader.dataset)}")

    images, labels = next(iter(train_loader))
    print(f"Batch image shape : {images.shape}")   # expect (32, 1, 64, 64)
    print(f"Batch label shape : {labels.shape}")   # expect (32,)
    print(f"Pixel range       : [{images.min():.3f}, {images.max():.3f}]")
