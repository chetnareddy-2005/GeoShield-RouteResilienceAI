import cv2
import networkx as nx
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

        if skeleton[y,x]:

            G.add_node((x,y))

            for dx in [-1,0,1]:
                for dy in [-1,0,1]:

                    nx_ = x + dx
                    ny_ = y + dy

                    if (
                        0 <= nx_ < cols
                        and
                        0 <= ny_ < rows
                    ):

                        if skeleton[ny_,nx_]:

                            G.add_edge(
                                (x,y),
                                (nx_,ny_)
                            )

# Original graph stats
print("\nBefore Failure")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

largest_before = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

print(
    "Largest Connected Component:",
    largest_before
)

# Find critical node
centrality = nx.betweenness_centrality(G)

critical_node = max(
    centrality,
    key=centrality.get
)

print(
    "\nRemoving Critical Node:",
    critical_node
)

# Remove node
G.remove_node(
    critical_node
)

# After failure
largest_after = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

print("\nAfter Failure")

print(
    "Largest Connected Component:",
    largest_after
)

damage = (
    largest_before
    -
    largest_after
)

print(
    "Connectivity Loss:",
    damage
)