import torch
import matplotlib.pyplot as plt

from src.load_data import RoadDataset
from models.unet import UNet

# Dataset
dataset = RoadDataset("data/train")

# First image
image, mask = dataset[0]

# Add batch dimension
image = image.unsqueeze(0)

# Load model
model = UNet()
model.eval()

with torch.no_grad():
    pred = model(image)

print(
    pred.min(),
    pred.max(),
    pred.mean()
)

pred = torch.sigmoid(pred)
pred = pred.squeeze().numpy()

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
    pred > 0.2,
    cmap="gray"
)
plt.title("Predicted Mask")

plt.show()