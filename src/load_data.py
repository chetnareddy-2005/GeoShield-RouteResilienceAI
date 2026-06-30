import os
import cv2
import torch
from torch.utils.data import Dataset

class RoadDataset(Dataset):

    def __init__(self, data_dir):
        self.data_dir = data_dir

        self.images = sorted([
            f for f in os.listdir(data_dir)
            if "_sat.jpg" in f
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        image_name = self.images[idx]
        mask_name = image_name.replace("_sat.jpg", "_mask.png")

        image_path = os.path.join(self.data_dir, image_name)
        mask_path = os.path.join(self.data_dir, mask_name)

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, 0)

        image = cv2.resize(image, (256,256))
        mask = cv2.resize(mask, (256,256))

        image = torch.tensor(image).permute(2,0,1).float()/255.0
        mask = torch.tensor(mask).unsqueeze(0).float()/255.0


        return image, mask