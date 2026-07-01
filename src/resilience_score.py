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

largest_before = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

# -------------------------------
# Weighted Critical Nodes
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

for node, _ in top_nodes[:TOP_K_FAILURES]:
    G.remove_node(node)

largest_after = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

# -------------------------------
# Resilience Score
# -------------------------------

resilience_score = (
    largest_after /
    largest_before
) * 100

print(f"\nResilience Score : {resilience_score:.2f}%")

# -------------------------------
# Risk Classification
# -------------------------------

if resilience_score >= 80:
    risk = "Low Risk"
elif resilience_score >= 60:
    risk = "Medium Risk"
elif resilience_score >= 40:
    risk = "High Risk"
else:
    risk = "Critical Risk"

print(f"Risk Level : {risk}")