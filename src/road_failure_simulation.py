import cv2
import networkx as nx
from skimage.morphology import skeletonize

from src.create_graph import create_road_graph

# -------------------------------
# Configuration
# -------------------------------

TOP_K_FAILURES = 5

# -------------------------------
# Load Mask
# -------------------------------

mask = cv2.imread(
    "data/train/104_mask.png",
    0
)

mask = cv2.resize(mask, (256, 256))

binary = mask > 0

skeleton = skeletonize(binary)

# -------------------------------
# Create Weighted Graph
# -------------------------------

G = create_road_graph(skeleton)

print("\n========== BEFORE FAILURE ==========")
print("Nodes :", G.number_of_nodes())
print("Edges :", G.number_of_edges())

largest_before = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

print("Largest Connected Component :", largest_before)

# -------------------------------
# Weighted Betweenness
# -------------------------------

centrality = nx.betweenness_centrality(
    G,
    weight="weight"
)

top_nodes = sorted(
    centrality.items(),
    key=lambda item: item[1],
    reverse=True
)

# -------------------------------
# Remove Top-K Critical Nodes
# -------------------------------

nodes_to_remove = [
    node
    for node, score in top_nodes[:TOP_K_FAILURES]
]

print("\nRemoving Critical Nodes:")

for node in nodes_to_remove:
    print(node)
    G.remove_node(node)

# -------------------------------
# After Failure
# -------------------------------

print("\n========== AFTER FAILURE ==========")

largest_after = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

print("Largest Connected Component :", largest_after)

connectivity_loss = (
    largest_before -
    largest_after
)

print("Connectivity Loss :", connectivity_loss)

resilience = (
    largest_after /
    largest_before
) * 100

print(f"Resilience Score : {resilience:.2f}%")