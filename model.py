import torch
import torch.nn as nn


class PlantDiseaseCNN(nn.Module):

    def __init__(self, num_classes=39):
        super().__init__()

        # Block 1: Learn basic features
        self.block1 = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Block 2: Learn more detailed features
        self.block2 = nn.Sequential(
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Block 3: Learn complex features
        self.block3 = nn.Sequential(
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Convert each feature map to one value
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        x = self.classifier(x)

        return x


if __name__ == "__main__":

    model = PlantDiseaseCNN(num_classes=39)

    sample_input = torch.randn(4, 3, 128, 128)
    output = model(sample_input)

    print("Custom CNN created successfully!")
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Total trainable parameters:", total_parameters)

    if torch.cuda.is_available():
        print("GPU detected:", torch.cuda.get_device_name(0))
    else:
        print("GPU not detected; CPU will be used.")