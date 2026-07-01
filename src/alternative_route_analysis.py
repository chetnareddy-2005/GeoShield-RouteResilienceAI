import cv2
import networkx as nx
from skimage.morphology import skeletonize

from src.create_graph import create_road_graph

#configuration
TOP_K_FAILURES = 5

mask = cv2.imread(
    "data/train/104_mask.png",
    0
)

mask = cv2.resize(mask, (256,256))

binary = mask > 0

skeleton = skeletonize(binary)

G = create_road_graph(skeleton)

# Get largest connected component
largest_component = max(
    nx.connected_components(G),
    key=len
)

# Create subgraph
subgraph = G.subgraph(largest_component).copy()

print("Largest Component Nodes:", subgraph.number_of_nodes())
print("Largest Component Edges:", subgraph.number_of_edges())

# ----------------------------------
# Select Source and Destination
# ----------------------------------

nodes = list(subgraph.nodes())

# Left-most node
source = min(nodes, key=lambda node: node[0])

# Right-most node
destination = max(nodes, key=lambda node: node[0])

print("\nSource Node      :", source)
print("Destination Node :", destination)

# ----------------------------------
# Original Shortest Path
# ----------------------------------

original_distance = nx.shortest_path_length(
    subgraph,
    source,
    destination,
    weight="weight"
)

print(f"\nOriginal Route Length : {original_distance:.2f}")

# ----------------------------------
# Find Critical Nodes
# ----------------------------------

centrality = nx.betweenness_centrality(
    subgraph,
    weight="weight"
)

top_nodes = sorted(
    centrality.items(),
    key=lambda item: item[1],
    reverse=True
)

nodes_to_remove = [
    node
    for node, score in top_nodes[:TOP_K_FAILURES]
]

# ----------------------------------
# Simulate Failure
# ----------------------------------

failed_graph = subgraph.copy()

for node in nodes_to_remove:
    if failed_graph.has_node(node):
        failed_graph.remove_node(node)

print("\nCritical Nodes Removed:")

for node in nodes_to_remove:
    print(node)


# ----------------------------------
# Alternative Route Analysis
# ----------------------------------

print("\n============= ROUTE RESILIENCE REPORT =============")

try:

    new_distance = nx.shortest_path_length(
        failed_graph,
        source,
        destination,
        weight="weight"
    )

    increase = (
        (new_distance - original_distance)
        / original_distance
    ) * 100

    print(f"Source                 : {source}")
    print(f"Destination            : {destination}")

    print(f"\nOriginal Route Length  : {original_distance:.2f}")
    print(f"New Route Length       : {new_distance:.2f}")

    print(f"Travel Increase        : {increase:.2f}%")

    print("\nAlternative Route      : AVAILABLE ✅")

except nx.NetworkXNoPath:

    print(f"Source                 : {source}")
    print(f"Destination            : {destination}")

    print("\nOriginal Route Length  : {:.2f}".format(original_distance))

    print("\nAlternative Route      : NOT AVAILABLE ❌")
    print("Network Disconnected")

except nx.NodeNotFound:

    print(f"Source                 : {source}")
    print(f"Destination            : {destination}")

    print("\nCritical node removal disconnected the route.")
    print("Alternative Route      : NOT AVAILABLE ❌")

print("\n===================================================")