import torch
import torch.nn as nn

class AgeGenderCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Feature extractor: each block halves the image size
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 128 -> 64

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 64 -> 32

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32 -> 16

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 16 -> 8
        )

        # Shared dense layer
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
        )

        # Two output heads
        self.age_head = nn.Linear(256, 1)      # predicts age as a number
        self.gender_head = nn.Linear(256, 2)   # scores for male / female

    def forward(self, x):
        x = self.features(x)
        x = self.shared(x)
        age = self.age_head(x).squeeze(1)      # shape: [batch]
        gender = self.gender_head(x)           # shape: [batch, 2]
        return age, gender


if __name__ == "__main__":
    model = AgeGenderCNN()
    dummy = torch.randn(32, 3, 128, 128)
    age_out, gender_out = model(dummy)
    print("Age output shape:", age_out.shape)
    print("Gender output shape:", gender_out.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))