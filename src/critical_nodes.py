import cv2
import networkx as nx
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# Load mask
mask = cv2.imread(
    "data/train/104_mask.png",
    0
)

mask = cv2.resize(mask, (256, 256))

# Convert to binary
binary = mask > 0

# Skeletonize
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

print(f"Nodes: {G.number_of_nodes()}")
print(f"Edges: {G.number_of_edges()}")

# Betweenness Centrality
centrality = nx.betweenness_centrality(G)

# Sort descending
top_nodes = sorted(
    centrality.items(),
    key=lambda x: x[1],
    reverse=True
)

print("\nTop 10 Critical Nodes:\n")

for node, score in top_nodes[:10]:
    print(
        f"Node: {node} | Score: {score:.4f}"
    )

# Most critical node
critical_node = top_nodes[0][0]

print(
    f"\nMost Critical Node: {critical_node}"
)

# Visualization
plt.figure(figsize=(8,8))

plt.imshow(
    skeleton,
    cmap="gray"
)

plt.scatter(
    critical_node[0],
    critical_node[1],
    s=250,
    c="red",
    marker="o",
    label="Critical Junction"
)

plt.title(
    "Critical Junction Detection"
)

plt.legend()

plt.axis("off")

plt.show()