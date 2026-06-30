import cv2
import networkx as nx
import matplotlib.pyplot as plt

from skimage.morphology import skeletonize

# Load mask
mask = cv2.imread(
    "data/train/104_mask.png",
    0
)

mask = cv2.resize(mask, (256,256))

binary = mask > 0

skeleton = skeletonize(binary)

# Create graph
G = nx.Graph()

rows, cols = skeleton.shape

for y in range(rows):
    for x in range(cols):

        if skeleton[y, x]:

            G.add_node((x, y))

            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:

                    nx_ = x + dx
                    ny_ = y + dy

                    if (
                        0 <= nx_ < cols
                        and
                        0 <= ny_ < rows
                    ):

                        if skeleton[ny_, nx_]:

                            G.add_edge(
                                (x, y),
                                (nx_, ny_)
                            )

plt.figure(figsize=(8,8))

plt.imshow(
    skeleton,
    cmap="gray"
)

plt.title(
    "Road Skeleton"
)

plt.show()

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
