import torch
import matplotlib.pyplot as plt

from src.load_data import RoadDataset
from models.unet import UNet
from src.occlusion_repair import repair_occlusions

# Dataset
dataset = RoadDataset("data/train")

# First image
image, mask = dataset[0]

# Add batch dimension
image = image.unsqueeze(0)

# Load model
model = UNet()

model.load_state_dict(
    torch.load("models/unet.pth", map_location="cpu")
)

model.eval()
with torch.no_grad():
    pred = model(image)

print(
    pred.min(),
    pred.max(),
    pred.mean()
)

pred = pred.squeeze().cpu().numpy()

# Convert probability map to binary mask
binary_mask = (pred > 0.2).astype("uint8") * 255

# Repair small occlusions
repaired_mask = repair_occlusions(binary_mask)

# Original image
img = image.squeeze().permute(1,2,0).numpy()

# Ground truth mask
gt_mask = mask.squeeze().numpy()

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img)
plt.title("Satellite")

plt.subplot(1,3,2)
plt.imshow(gt_mask,cmap="gray")
plt.title("Actual Mask")

plt.subplot(1,3,3)
plt.imshow(
    repaired_mask,
    cmap="gray"
)
plt.title("Occlusion-Repaired Mask")

plt.show()