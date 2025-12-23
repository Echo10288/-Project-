"""
CNN Model Definition - Using EfficientNet-B0 for Transfer Learning
"""
import torch
import torch.nn as nn
from torchvision import models
import ssl
import config

# Fix SSL certificate verification issue for downloading pretrained weights
ssl._create_default_https_context = ssl._create_unverified_context


class CatClassifier(nn.Module):
    """Cat Classifier - Based on EfficientNet-B0"""

    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=True):
        """
        Args:
            num_classes: Number of classes
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze the backbone network
        """
        super(CatClassifier, self).__init__()

        # Load pretrained EfficientNet-B0 model
        if pretrained:
            # Use new API to load pretrained weights
            weights = models.EfficientNet_B0_Weights.DEFAULT
            self.backbone = models.efficientnet_b0(weights=weights)
            print("Loaded EfficientNet-B0 pretrained weights")
        else:
            self.backbone = models.efficientnet_b0(weights=None)
            print("Training EfficientNet-B0 from scratch")

        # Freeze backbone parameters (transfer learning)
        if freeze_backbone:
            for param in self.backbone.features.parameters():
                param.requires_grad = False
            print("Frozen backbone network, training classifier only")

        # Get EfficientNet-B0 feature dimensions
        in_features = self.backbone.classifier[1].in_features

        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        """Forward pass"""
        return self.backbone(x)

    def unfreeze_backbone(self):
        """Unfreeze backbone network for fine-tuning"""
        for param in self.backbone.features.parameters():
            param.requires_grad = True
        print("Unfrozen backbone network, starting fine-tuning")


def get_model(num_classes=None, pretrained=None, device=None):
    """
    Create model and move to specified device

    Args:
        num_classes: Number of classes
        pretrained: Whether to use pretrained weights
        device: Device ('cuda' or 'cpu')

    Returns:
        model: Model instance
    """
    if num_classes is None:
        num_classes = config.NUM_CLASSES
    if pretrained is None:
        pretrained = config.PRETRAINED
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = CatClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=True  # Initially freeze backbone
    )

    model = model.to(device)
    print(f"Model moved to device: {device}")

    # Calculate parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    return model


if __name__ == "__main__":
    # Test model
    print("Testing model creation...")
    model = get_model()

    # Test forward pass
    x = torch.randn(4, 3, 224, 224)
    if torch.cuda.is_available():
        x = x.cuda()

    with torch.no_grad():
        output = model(x)

    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print("Model test successful!")
