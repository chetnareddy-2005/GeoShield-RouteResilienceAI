import sys
import os
import cv2
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.prediction_utils import predict_mask

def main():
    print("Testing Prediction Module...")
    # Use 104_sat.jpg as sample image based on data/train directory
    image_path = os.path.join(os.path.dirname(__file__), "..", "data", "train", "104_sat.jpg")
    output_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "test_mask.png")
    
    # Load sample satellite image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load {image_path}")
        return
        
    # Run predict_mask()
    mask = predict_mask(image)
    
    # Print mask shape, unique values
    print("Mask Shape:", mask.shape)
    print("Unique Values:", np.unique(mask))
    
    # Save the predicted mask
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, mask)
    print(f"Saved predicted mask to {output_path}")

if __name__ == "__main__":
    main()
