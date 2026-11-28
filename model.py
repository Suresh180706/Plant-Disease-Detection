import torch
import torch.nn as nn
from torchvision import models


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LEGACY_MEAN = (0.5, 0.5, 0.5)
LEGACY_STD = (0.5, 0.5, 0.5)


class PlantDiseaseCNN(nn.Module):
    """Legacy 3-block custom CNN kept for checkpoint backward compatibility."""

    def __init__(self, num_classes=39):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def get_arch_defaults(arch):
    """Return default input resolution and normalization stats for an architecture."""
    if arch == "custom_cnn":
        return 128, LEGACY_MEAN, LEGACY_STD
    if arch in {"efficientnet_b0", "resnet34", "mobilenet_v3_large"}:
        return 224, IMAGENET_MEAN, IMAGENET_STD
    raise ValueError(f"Unsupported model architecture: {arch}")


def build_model(arch="efficientnet_b0", num_classes=39, pretrained=True, dropout=0.3):
    """Build a plant disease classification CNN for the requested architecture."""
    if arch == "custom_cnn":
        return PlantDiseaseCNN(num_classes=num_classes)

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model architecture: {arch}")


def load_checkpoint(checkpoint_path, device):
    """Load a PyTorch checkpoint dictionary safely across PyTorch versions."""
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def load_model_from_checkpoint(checkpoint_path, device):
    """Instantiate the matching architecture and load weights from a checkpoint."""
    checkpoint = load_checkpoint(checkpoint_path, device)
    class_names = checkpoint["class_names"]
    arch = checkpoint.get("arch", "custom_cnn")
    default_size, default_mean, default_std = get_arch_defaults(arch)

    image_size = int(checkpoint.get("image_size", default_size))
    norm_mean = tuple(checkpoint.get("norm_mean", default_mean))
    norm_std = tuple(checkpoint.get("norm_std", default_std))

    model = build_model(
        arch=arch,
        num_classes=len(class_names),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    metadata = {
        "arch": arch,
        "image_size": image_size,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "epoch": checkpoint.get("epoch"),
        "val_accuracy": checkpoint.get("val_accuracy"),
        "healthy_val_accuracy": checkpoint.get("healthy_val_accuracy"),
    }
    return model, class_names, metadata


if __name__ == "__main__":
    model = build_model(arch="efficientnet_b0", num_classes=39, pretrained=False)
    sample_input = torch.randn(2, 3, 224, 224)
    output = model(sample_input)
    total_params = sum(p.numel() for p in model.parameters())
    print("Improved CNN (efficientnet_b0) created successfully!")
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", f"{total_params:,}")
