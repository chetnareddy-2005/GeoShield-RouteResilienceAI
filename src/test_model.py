import sys
import os

sys.path.append(os.path.abspath("."))

from models.unet import UNet
import torch

model = UNet()

x = torch.randn(1,3,1024,1024)

y = model(x)

print("Output Shape:", y.shape)