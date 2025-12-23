"""
Data Loader - Load and preprocess cat images
"""
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import config

class CatDataset(Dataset):
    """Cat Image Dataset"""

    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir: Data directory path
            transform: Image transformation operations
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(config.CLASS_NAMES)}

        # Iterate through each class folder
        for class_name in config.CLASS_NAMES:
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Folder {class_dir} does not exist")
                continue

            # Get all images in this class
            for img_path in class_dir.glob("*.jpg"):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))

        print(f"Loaded {len(self.samples)} images")
        print(f"Class distribution: ", end="")
        for class_name in config.CLASS_NAMES:
            count = sum(1 for _, label in self.samples if label == self.class_to_idx[class_name])
            print(f"{class_name}: {count} ", end="")
        print()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transformation
        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(is_training=True):
    """
    Get image transformation operations

    Args:
        is_training: Whether in training mode (use data augmentation during training)

    Returns:
        transforms.Compose: Image transformation operations
    """
    if is_training:
        # Training: data augmentation
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),  # Random horizontal flip
            transforms.RandomRotation(15),  # Random rotation
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # Color jitter
            transforms.ToTensor(),
            transforms.Normalize(mean=config.MEAN, std=config.STD)
        ])
    else:
        # Validation/testing: basic transformation only
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.MEAN, std=config.STD)
        ])


def get_data_loaders(data_dir=None, batch_size=None, include_test=False):
    """
    Create training, validation, and optionally test data loaders

    Args:
        data_dir: Data directory (defaults to config setting)
        batch_size: Batch size (defaults to config setting)
        include_test: Whether to create test loader (default: False)

    Returns:
        If include_test=False: train_loader, val_loader
        If include_test=True: train_loader, val_loader, test_loader
    """
    if data_dir is None:
        data_dir = config.DATA_DIR
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    # Create full dataset
    full_dataset = CatDataset(data_dir, transform=get_transforms(is_training=False))

    # Split into training, validation, and test sets
    total_size = len(full_dataset)

    if include_test:
        train_size = int(total_size * config.TRAIN_SPLIT)
        val_size = int(total_size * config.VAL_SPLIT)
        test_size = total_size - train_size - val_size

        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)  # Fixed random seed for reproducibility
        )
    else:
        train_size = int(total_size * config.TRAIN_SPLIT)
        val_size = total_size - train_size

        train_dataset, val_dataset = random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )

    if include_test:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=True
        )

        print(f"\nData split:")
        print(f"Training set: {train_size} images")
        print(f"Validation set: {val_size} images")
        print(f"Test set: {test_size} images")

        return train_loader, val_loader, test_loader
    else:
        print(f"\nData split:")
        print(f"Training set: {train_size} images")
        print(f"Validation set: {val_size} images")

        return train_loader, val_loader


if __name__ == "__main__":
    # Test data loader
    print("Testing data loader...")
    train_loader, val_loader = get_data_loaders()

    # Get one batch
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels: {labels}")
    print("Data loader test successful!")
