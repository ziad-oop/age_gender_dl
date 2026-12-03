import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset_class import FaceDataset
from model import AgeGenderCNN


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset = FaceDataset("dataset")
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=2)

    model = AgeGenderCNN().to(device)
    age_criterion = nn.L1Loss()
    gender_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    EPOCHS = 10

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for images, ages, genders in train_loader:
            images, ages, genders = images.to(device), ages.to(device), genders.to(device)

            optimizer.zero_grad()
            age_pred, gender_pred = model(images)

            loss = age_criterion(age_pred, ages) / 10 + gender_criterion(gender_pred, genders)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        age_error = 0.0
        correct = 0
        with torch.no_grad():
            for images, ages, genders in test_loader:
                images, ages, genders = images.to(device), ages.to(device), genders.to(device)
                age_pred, gender_pred = model(images)

                age_error += torch.abs(age_pred - ages).sum().item()
                correct += (gender_pred.argmax(dim=1) == genders).sum().item()

        mae = age_error / len(test_set)
        acc = 100 * correct / len(test_set)
        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Train loss: {train_loss/len(train_loader):.3f} | "
              f"Test age MAE: {mae:.2f} years | "
              f"Test gender acc: {acc:.1f}%")

    torch.save(model.state_dict(), "age_gender_model.pth")
    print("Model saved to age_gender_model.pth")


if __name__ == "__main__":
    main()