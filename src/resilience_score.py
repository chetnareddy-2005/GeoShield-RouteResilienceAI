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

        if skeleton[y, x]:

            G.add_node((x, y))

            for dx in [-1,0,1]:
                for dy in [-1,0,1]:

                    nx_ = x + dx
                    ny_ = y + dy

                    if (
                        0 <= nx_ < cols
                        and
                        0 <= ny_ < rows
                    ):

                        if skeleton[ny_, nx_]:

                            G.add_edge(
                                (x,y),
                                (nx_,ny_)
                            )

# Before failure
largest_before = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

# Critical node
centrality = nx.betweenness_centrality(G)

critical_node = max(
    centrality,
    key=centrality.get
)

# Remove node
G.remove_node(critical_node)

largest_after = len(
    max(
        nx.connected_components(G),
        key=len
    )
)

# Resilience Score
resilience_score = (
    largest_after /
    largest_before
) * 100

print(
    f"Resilience Score: {resilience_score:.2f}%"
)

# Risk Level
if resilience_score >= 80:
    risk = "Low Risk"
elif resilience_score >= 60:
    risk = "Medium Risk"
else:
    risk = "High Risk"

print(
    f"Risk Level: {risk}"
)