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
from models.attention_unet import AttentionUNet

# Dataset
dataset = RoadDataset("data/train")

# Small batch size because laptop
loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

# Model
model = AttentionUNet()

# Resume Training if checkpoint exists
if os.path.exists("models/attention_unet.pth"):

    print("Found existing checkpoint.")

    model.load_state_dict(
        torch.load(
            "models/attention_unet.pth",
            map_location="cpu"
        )
    )

    print("Resuming previous training...")



# Loss
criterion = torch.nn.BCELoss()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("Attention U-Net Training Started...")

for epoch in range(13):

    print(f"\nEpoch {epoch+1}/13")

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
    f"Epoch {epoch+1} | Batch {batch_idx+1}/{len(loader)} | Loss: {loss.item():.4f}"
)

    torch.save(
        model.state_dict(),
        "models/attention_unet.pth" 
    )

    print(
        f"Epoch {epoch+1} Saved"
    )

    print("Dataset Size:", len(dataset))
    print("Total Batches:", len(loader))


print("Attention U-Net Training Complete!")