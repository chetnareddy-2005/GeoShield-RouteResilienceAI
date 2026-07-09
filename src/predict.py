import torch
import matplotlib.pyplot as plt

from src.load_data import RoadDataset
from models.unet import UNet
from models.attention_unet import AttentionUNet
from src.occlusion_repair import repair_occlusions


# ----------------------------------
# Configuration
# ----------------------------------

MODEL_NAME = "unet"
# MODEL_NAME = "attention_unet"


# ----------------------------------
# Dataset
# ----------------------------------

dataset = RoadDataset("data/train")

image, mask = dataset[0]

image = image.unsqueeze(0)


# ----------------------------------
# Load Model
# ----------------------------------

if MODEL_NAME == "unet":

    model = UNet()
    weight_path = "models/unet.pth"

elif MODEL_NAME == "attention_unet":

    model = AttentionUNet()
    weight_path = "models/attention_unet.pth"

else:

    raise ValueError("Invalid Model Name")


model.load_state_dict(
    torch.load(
        weight_path,
        map_location="cpu"
    )
)

model.eval()


# ----------------------------------
# Prediction
# ----------------------------------

with torch.no_grad():

    pred = model(image)


print(
    pred.min(),
    pred.max(),
    pred.mean()
)


pred = pred.squeeze().cpu().numpy()


# ----------------------------------
# Threshold
# ----------------------------------

binary_mask = (
    pred > 0.2
).astype("uint8") * 255


# ----------------------------------
# Occlusion Repair
# ----------------------------------

repaired_mask = repair_occlusions(
    binary_mask
)


# ----------------------------------
# Visualization
# ----------------------------------

img = image.squeeze().permute(
    1,
    2,
    0
).numpy()

gt_mask = mask.squeeze().numpy()


plt.figure(figsize=(12,4))


plt.subplot(1,3,1)
plt.imshow(img)
plt.title("Satellite Image")


plt.subplot(1,3,2)
plt.imshow(
    gt_mask,
    cmap="gray"
)
plt.title("Ground Truth")


plt.subplot(1,3,3)
plt.imshow(
    repaired_mask,
    cmap="gray"
)
plt.title(
    f"{MODEL_NAME} + Occlusion Repair"
)

plt.show()