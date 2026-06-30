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

import cv2
import torch
import numpy as np

from models.unet import UNet

MODEL_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "models",
        "unet.pth"
    )
)

model = UNet()

try:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    print("Model loaded successfully")

except Exception as e:

    print(
        f"Model loading failed: {e}"
    )

model.eval()


def predict_mask(uploaded_image):

    image = cv2.cvtColor(
        uploaded_image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (256,256)
    )

    tensor = (
        torch.tensor(image)
        .permute(2,0,1)
        .float()
        /255.0
    )

    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        prediction = model(tensor)


    prediction = (
        prediction
        .squeeze()
        .cpu()
        .numpy()
    )

    print(
        "MIN:",
        prediction.min()
    )

    print(
        "MAX:",
        prediction.max()
    )

    print(
        "MEAN:",
        prediction.mean()
    )


    mask = (
        prediction > 0.2
    ).astype(np.uint8) * 255

    print("Mask Sum:", mask.sum())

    print("Mask Shape:", mask.shape)

    print("Unique Values:", np.unique(mask))

    return mask