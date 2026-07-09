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
from models.attention_unet import AttentionUNet

# ----------------------------------
# Device
# ----------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ----------------------------------
# Cache Loaded Models
# ----------------------------------

loaded_models = {}
print("NEW prediction_utils.py LOADED")

def predict_mask(uploaded_image, model_name):
    print("Arguments:", model_name)

    # Load the appropriate model
    if model_name not in loaded_models:
        if model_name == "unet":
            model = UNet()
        elif model_name == "attention_unet":
            model = AttentionUNet()
        else:
            raise ValueError("Invalid Model Selected")

        try:
            model = model.to(device)
            model.load_state_dict(
                torch.load(
                    os.path.abspath(
                        os.path.join(
                            os.path.dirname(__file__),
                            "..",
                            "models",
                            f"{model_name}.pth"
                        )
                    ),
                    map_location=device
                )
            )
            loaded_models[model_name] = model
        except Exception as e:
            print(f"Model loading failed: {e}")
            raise

    model = loaded_models[model_name]
    model.eval()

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