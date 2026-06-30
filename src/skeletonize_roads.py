import cv2
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# Load mask
mask = cv2.imread(
    "data/train/104_mask.png",
    0
)

# Resize
mask = cv2.resize(mask, (256,256))

# Convert to binary
binary = mask > 0

# Skeletonization
skeleton = skeletonize(binary)

# Display
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(mask, cmap="gray")
plt.title("Original Road Mask")

plt.subplot(1,2,2)
plt.imshow(skeleton, cmap="gray")
plt.title("Road Skeleton")

plt.show()