import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, random_split

class FaceDataset(Dataset):
    def __init__(self, dataset_path, size=128):
        self.dataset_path = dataset_path
        self.size = size
        self.files = []

        # Keep only files with valid age/gender labels
        for f in os.listdir(dataset_path):
            parts = f.split("_")
            try:
                int(parts[0])
                int(parts[1])
                self.files.append(f)
            except (ValueError, IndexError):
                continue

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        parts = filename.split("_")
        age = float(parts[0])
        gender = int(parts[1])

        image = cv2.imread(os.path.join(self.dataset_path, filename))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)   # BGR -> RGB
        image = cv2.resize(image, (self.size, self.size))
        image = image / 255.0                            # normalize to 0-1

        # HWC -> CHW, then to tensor
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)

        return image, torch.tensor(age, dtype=torch.float32), torch.tensor(gender, dtype=torch.long)

if __name__ == "__main__":
    dataset = FaceDataset("dataset")
    print("Total samples:", len(dataset))

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    print("Train:", len(train_set), "Test:", len(test_set))

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    images, ages, genders = next(iter(train_loader))
    print("Image batch shape:", images.shape)


