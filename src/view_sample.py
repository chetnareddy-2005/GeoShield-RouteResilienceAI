import cv2
import matplotlib.pyplot as plt

image_path = "data/train/104_sat.jpg"
mask_path = "data/train/104_mask.png"

# Read satellite image
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Read road mask
mask = cv2.imread(mask_path, 0)

# Display
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(image)
plt.title("Satellite Image")

plt.subplot(1,2,2)
plt.imshow(mask, cmap="gray")
plt.title("Road Mask")

plt.show()