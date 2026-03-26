"""
GestureNet — custom CNN for hand gesture classification.

Architecture:
    Input  : (B, 1, 64, 64)  — grayscale, single channel
    Block 1: Conv(1→32)  → BN → ReLU → MaxPool(2)  → (B, 32, 32, 32)
    Block 2: Conv(32→64) → BN → ReLU → MaxPool(2)  → (B, 64, 16, 16)
    Block 3: Conv(64→128)→ BN → ReLU → MaxPool(2)  → (B,128,  8,  8)
    Flatten : 128 × 8 × 8 = 8192
    FC1    : Linear(8192, 256) → ReLU → Dropout(0.5)
    FC2    : Linear(256, 10)   — raw logits (no softmax)
"""

import torch
import torch.nn as nn


class GestureNet(nn.Module):
    """Custom CNN for 10-class hand gesture recognition.

    Trained from scratch — no pretrained weights, no transfer learning.

    Args:
        num_classes: Number of output classes (default 10).
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()

        self.features = nn.Sequential(
            # --- Conv Block 1 ---
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # --- Conv Block 2 ---
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # --- Conv Block 3 ---
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Flattened size: 128 channels × 8 × 8 spatial = 8192
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 1, 64, 64).

        Returns:
            Raw logits of shape (B, num_classes). Do NOT apply softmax here —
            nn.CrossEntropyLoss expects raw logits.
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)  # (B, 128, 8, 8) → (B, 8192)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = GestureNet(num_classes=10)
    print(model)

    dummy = torch.randn(1, 1, 64, 64)
    output = model(dummy)
    print(f"\nInput shape  : {dummy.shape}")
    print(f"Output shape : {output.shape}")   # expect torch.Size([1, 10])

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params    : {total_params:,}")
    print(f"Trainable params: {trainable:,}")
