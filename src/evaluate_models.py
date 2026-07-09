import torch
import cv2
import numpy as np

from torch.utils.data import DataLoader

from models.unet import UNet
from models.attention_unet import AttentionUNet

from src.load_data import RoadDataset

# ----------------------------------
# Load Dataset
# ----------------------------------

dataset = RoadDataset("data/train")

print(f"Total Images : {len(dataset)}")

# ----------------------------------
# DataLoader
# ----------------------------------

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False
)

print(f"Total Batches : {len(loader)}")

# ----------------------------------
# Load Model
# ----------------------------------

def load_model(model_name, model_path):

    if model_name == "unet":
        model = UNet()

    elif model_name == "attention_unet":
        model = AttentionUNet()

    else:
        raise ValueError("Invalid model name")

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu"
        )
    )

    model.eval()

    return model

def calculate_iou(pred_mask, true_mask):
    """
    Calculate Intersection over Union (IoU)
    """

    pred_mask = pred_mask.astype(bool)
    true_mask = true_mask.astype(bool)

    intersection = (pred_mask & true_mask).sum()
    union = (pred_mask | true_mask).sum()

    if union == 0:
        return 1.0

    return intersection / union

def calculate_dice(pred_mask, true_mask):
    """
    Calculate Dice Score
    """

    pred_mask = pred_mask.astype(bool)
    true_mask = true_mask.astype(bool)

    intersection = (pred_mask & true_mask).sum()

    total = pred_mask.sum() + true_mask.sum()

    if total == 0:
        return 1.0

    return (2 * intersection) / total

def calculate_precision_recall(pred_mask, true_mask):
    """
    Calculate Precision and Recall
    """

    pred_mask = pred_mask.astype(bool)
    true_mask = true_mask.astype(bool)

    tp = (pred_mask & true_mask).sum()
    fp = (pred_mask & (~true_mask)).sum()
    fn = ((~pred_mask) & true_mask).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    return precision, recall

# ----------------------------------
# Evaluate IoU
# ----------------------------------
def evaluate_iou(model):

    total_iou = 0
    total_dice = 0
    total_precision = 0
    total_recall = 0
    count = 0

    with torch.no_grad():

        for images, masks in loader:

            predictions = model(images)
            predictions = (predictions > 0.2).float()

            for pred, gt in zip(predictions, masks):

                pred = pred.squeeze().numpy()
                gt = (gt.squeeze() > 0.5).numpy()

                total_iou += calculate_iou(pred, gt)
                total_dice += calculate_dice(pred, gt)
                precision, recall = calculate_precision_recall(pred, gt)
                total_precision += precision
                total_recall += recall
                count += 1

                if count == 100:
                    return (
    total_iou / count,
    total_dice / count,
    total_precision / count,
    total_recall / count
)

    

# ----------------------------------
# Evaluate U-Net
# ----------------------------------

unet = load_model(
    "unet",
    "models/unet.pth"
)


unet_iou, unet_dice, unet_precision, unet_recall = evaluate_iou(unet)

print(f"\nU-Net IoU : {unet_iou:.4f}")
print(f"U-Net Dice : {unet_dice:.4f}")
print(f"U-Net Precision : {unet_precision:.4f}")
print(f"U-Net Recall : {unet_recall:.4f}")



# ----------------------------------
# Evaluate Attention U-Net
# ----------------------------------

attention_unet = load_model(
    "attention_unet",
    "models/attention_unet.pth"
)

att_iou, att_dice, att_precision, att_recall = evaluate_iou(
    attention_unet
)

print("\nAttention U-Net Results")

print(f"Attention IoU       : {att_iou:.4f}")
print(f"Attention Dice      : {att_dice:.4f}")
print(f"Attention Precision : {att_precision:.4f}")
print(f"Attention Recall    : {att_recall:.4f}")