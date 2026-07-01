import cv2
import networkx as nx
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

from src.create_graph import create_road_graph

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

# Create weighted graph
G = create_road_graph(skeleton)

print(f"Nodes: {G.number_of_nodes()}")
print(f"Edges: {G.number_of_edges()}")

# Weighted Betweenness Centrality
centrality = nx.betweenness_centrality(
    G,
    weight="weight"
)

# Sort descending
top_nodes = sorted(
    centrality.items(),
    key=lambda x: x[1],
    reverse=True
)

print("\nTop 10 Critical Nodes:\n")

for node, score in top_nodes[:10]:
    print(f"Node: {node} | Score: {score:.4f}")

# Most critical node
critical_node = top_nodes[0][0]

print(f"\nMost Critical Node: {critical_node}")

# Visualization
plt.figure(figsize=(8, 8))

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

plt.title("Weighted Critical Junction Detection")

plt.legend()

plt.axis("off")

plt.show()