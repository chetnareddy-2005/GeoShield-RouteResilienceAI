import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

import torch
from torch.utils.data import DataLoader

from src.load_data import RoadDataset
from models.unet import UNet

# Dataset
dataset = RoadDataset("data/train")

# Small batch size because laptop
loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

# Model
model = UNet()

# Loss
criterion = torch.nn.BCELoss()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("Training Started...")

for epoch in range(3):

    print(f"\nEpoch {epoch+1}/3")

    for batch_idx, (images, masks) in enumerate(loader):

        predictions = model(images)

        loss = criterion(
            predictions,
            masks
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        if batch_idx % 100 == 0:

            print(
                f"Batch {batch_idx} | Loss: {loss.item():.4f}"
            )

    torch.save(
        model.state_dict(),
        "models/unet.pth"
    )

    print(
        f"Epoch {epoch+1} Saved"
    )

    print("Dataset Size:", len(dataset))
    print("Total Batches:", len(loader))


torch.save(model.state_dict(),"models/unet.pth")

print("Training Complete!")