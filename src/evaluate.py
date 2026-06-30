import torch

def iou_score(pred, target):

    pred = pred > 0.5
    target = target > 0.5

    intersection = (pred & target).float().sum()
    union = (pred | target).float().sum()

    iou = intersection / (union + 1e-6)

    return iou

# Example

pred = torch.tensor([
    [1,1,0],
    [1,0,0]
])

target = torch.tensor([
    [1,1,1],
    [1,0,0]
])

score = iou_score(pred, target)

print("IoU Score =", score.item())